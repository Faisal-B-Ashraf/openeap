"""Sentences and rows of the EAP that depend on the dam: its stream, the reservoir levels at which each emergency level begins, how far down the valley the failure matters, and the model behind the maps."""

from __future__ import annotations

import re
from datetime import datetime
from textwrap import shorten
from typing import Any, Optional

from ..breach import RIGID
from ..data.nid import owners, stream_name

SHOWN = ("method", "length_mi", "xs_spacing_ft", "cell_ft", "sunny_day_cell_ft", "n_by", "manning_n", "channel_n", "outlet", "outlet_level_ft", "outlet_slope", "solver", "equation", "step_s", "sdf_hours", "sunny_day_hours")
"""The variables of the HEC-RAS model that a reviewer asks for first."""

ROLES = [
    ["Dam owner", "Finds out what is happening at the dam and judges it, sets the emergency level (Section 4), makes the calls on the flowchart, takes the measures at the dam and writes down what was done. After every emergency, goes "
                  "through it with everyone who took part."],
    ["Emergency management of the county or city, reached through 911", "Warns the people in the flooded area and moves them out, closes roads, opens shelters, and ends the emergency response. The dam owner does not take over the evacuation. "
                  "Where a house or a campground right below the dam would be flooded within minutes, both agree beforehand that the owner calls there directly."],
    ["Monitor at the dam, named by the dam owner", "Stays in sight of the dam from the beginning of an incident to its end, and reports every change."],
    ["Dam safety office of the state", "Advises the dam owner and the emergency managers on the condition of the dam."],
    ["National Weather Service", "Issues flash flood warnings, and gives the forecast of rain and river levels."],
    ["EAP coordinator, named by the dam owner", "Keeps this plan up to date and sends out revisions, sets up training and exercises, and answers questions about the plan."],
]
"""Who does what, after FEMA P-64 (2013), Chapter II, General Responsibilities."""


UNITS = {"ft": "ft", "cfs": "cfs", "pct": "%", "sqmi": "sq mi", "acft": "ac-ft", "mi": "mi", "hr": "hr", "in": "in", "acres": "acres"}
SHORT = ("nid", "fema", "pmp", "sdf", "eap", "usgs", "noaa", "nrcs")  # written in capitals
FACTS = {"dam.line": "Dam: line of the crest", "nid.conditionAssessDetail": "NID: condition of the dam", "nid.eapLastRevDate": "NID: last revision of the EAP", "nid.designerNames": "NID: designed by", "dam.area_in_acres": "Drainage area on record, read as acres", "dam.mapped_stream": "Mapped stream near the dam that has the area on record", "dam.stream_further_off": "Next mapped stream that has the area on record", "watershed.nhdplus_comid": "Stream reach at the dam (number in the NHDPlus map)", "watershed.downstream_flowline": "Stream below the dam", "dam.nid_id": "Dam: number in the national inventory", "dam.river": "Dam: its stream", "dam.place": "Dam: where it stands",
         "breach.sunny_day_from": "Breach: the level from which the dam fails on a sunny day",
         "downstream.mainstem_names": "Streams that the flood follows", "downstream.reach_end_area_sqmi": "Drainage area at the end of the studied reach", "downstream.river_end": "End of the river", "downstream.overland": "Where the flood runs over land, past the end of the mapped stream", "dam.own_stream": "The dam's own stream, which is not on the national map", "dam.watershed": "Watershed of the dam in the lidar", "dam.lidar_drainage_area_sqmi": "Drainage area of the dam in the lidar, beside the map's", "downstream.open_water": "Where the stream comes out into open tidal water",
         "downstream.high_tide_navd88_ft": "The sea there at high tide (mean higher high water)", "downstream.lake_level_navd88_ft": "Level of the lake at the river's end", "reservoir.water_surface_project_datum_ft": "Reservoir: water surface on the lidar's flight date (project datum)",
         "reservoir.shape": "Reservoir: water behind the dam by level, from the lidar", "reservoir.other_structures": "Reservoir: other dams and dikes that hold it", "reservoir.water_surface_navd88_ft": "Reservoir: water surface on the lidar's flight date", "downstream.locations": "Places below the dam that the EAP reports on", "dam.lidar_crest_check": "Dam: can its crest be told from the ground in the lidar",
         "dam.crest_elev_navd88_ft": "Dam: its top in the lidar",
         "dam.toe_surface_navd88_ft": "Dam: ground or water at its foot in the lidar", "dam.crest_above_toe_ft": "Dam: its top above that ground or water",
         "dam.crest_above_foot_ft": "Dam: its top above the foot of its downstream face in the lidar", "project.datum_offset_ft": "Level of the project's zero (NAVD88)",
         "fema.effective_study": "FEMA: flood insurance study in force", "fema.lettered_xs": "FEMA: lettered cross sections", "downstream.fema_zones": "Downstream: FEMA flood zones", "downstream.parcels_status": "Downstream: tax parcels on the state's map",
         "downstream.screening_flood": "Downstream: rough flood, for the search of what it could reach", "breach.selected_method": "Breach formula", "breach.bottom_elev_ft": "Bottom of the breach", "dam.crest_elev_ft": "Top of dam: elevation",
         "dam.crest_coefficient": "Top of dam: weir coefficient", "hydrology.areal_reduction": "Areal reduction factor of the storm", "hydrology.baseflow_cfs": "Base flow", "hydrology.flow_ratio": "Ratio applied to the flood of the design storm",
         "hydrology.impervious_pct": "Impervious area", "hydrology.initial_abstraction_ratio": "Initial abstraction, as a share of the retention", "hydrology.peak_rate_factor": "Peak rate factor of the unit hydrograph",
         "hydrology.storm_duration_hr": "Storm duration", "hydrology.storm_method": "Storm type", "hydrology.storm_peak_pct": "When the heaviest rain falls", "hydrology.timestep_min": "Time step of the rainfall-runoff model"}
PARTS = {"q": "peak at the dam", "base": "spillway's flow", "volume": "water behind the dam", "manning n": "Manning's n", "half width": "width to each side"}
"""What the parts of a fact are called, where their short names in the record say too little."""
UNSAID = ("crest share", "drop share")  # how sure the search was: for the log, not for readers


def _said(f) -> str:
    """What a fact says. Some of them hold more than a reader wants to know: how sure the search was, and what the program did with it."""
    if f.key in ("reservoir.shape", "reservoir.other_structures", "downstream.river_end", "downstream.open_water", "downstream.overland", "dam.own_stream", "dam.watershed", "dam.area_in_acres", "dam.mapped_stream", "dam.stream_further_off"):
        return f.note
    if f.key == "downstream.parcels_status" and isinstance(f.value, dict):
        there = f.value.get("covered")
        return f"{f.value.get('count') or 0:,} along the river" if there else "the service did not answer" if there is None else "none along this river"
    if f.key == "dam.line" and isinstance(f.value, dict) and f.value.get("crest_ft") is not None:
        water = f.value.get("water_ft")
        return f"top at {fact_value(f.value['crest_ft'], 'ft NAVD88')}" + ("" if water is None else f", the lake at {fact_value(water, 'ft')}") + f"; {f.note}"
    if f.key == "dam.lidar_crest_check" and isinstance(f.value, str):
        return re.sub("^resolved ", "yes, ", re.sub("^not resolved", "no", f.value))
    return fact_value(f.value, f.units or "")


GONE = {"dam.crest_low_point_navd88_ft", "dam.crest_profile"}  # up to version 0.12 the research took them along a straight line, which leaves the dam where that bends


def source_rows(facts) -> list[list[str]]:
    """The facts that came from official sources: what, how much, from where, when."""
    link = lambda url: f" ({url if len(url) <= 300 else url.split('?')[0]})" if url else ""  # noqa: E731 - a question with a whole polygon in it is no address to read
    return [[fact_name(f.key), shorten(_said(f), 120, placeholder=" …"), f"{f.source}{link(f.url or '')}", local_day(f.retrieved)] for f in facts if f.key not in GONE]


def input_source(text: str) -> str:
    """Where an input came from. Guided setup writes a word before it that says of what kind the source is."""
    kind, _, rest = text.partition(":")
    said = {"nid": "", "research": "", "user": "Given by the user: ", "assumed": "Assumed: ", "default": "OpenEAP's default: ", "file": "From a file: ", "document": "From a document: ", "chat": "Said to the helper: "}.get(kind.strip())
    return shorten(text if said is None or not rest else said + rest.strip(), 400, placeholder=" …")


def signatures(p) -> list[tuple]:
    """Everyone with a part in the plan signs it: FEMA P-64 (2013), Front Matter."""
    d, pe = p.dam, p.project.pe_of_record
    rows = [*(["Dam owner", x] for x in owners(d.owner) or [""]), ["Professional Engineer of record", pe or ""]]
    rows += [[c.role, " ".join(x for x in (c.organization, c.name) if x)] for c in p.contacts if not re.search(r"dam owner|\b911\b", c.role, re.I)]
    return [("p", "Everyone with a part in this plan signs it, and so shows that they know the plan and what it asks of them."),
            ("form", ["Part in the plan", "Organization and name", "Signature", "Date"], [[*r, "", ""] for r in rows])]


def validated(run) -> str:
    """Whether an official source confirms the floods on the maps, as the gate of the hydraulics stage says it."""
    rep = run.reports.get("hydraulics")
    return next((c.message for c in rep.checks if c.id == "hydraulics.validated"), "") if rep else ""


def against_fema(run) -> list[tuple]:
    """The river of the model against FEMA's levels, section by section. Nothing where they were never compared, or where the model has changed since: then the record has no comparison."""
    rows = run.record.get("ras.fema_comparison") or []
    if not rows:
        return []
    ways = len({x.get("way", "") for x in rows}) > 1
    said = next((c.message for c in run.reports["hydraulics"].checks if c.id == "hydraulics.fema_validation"), "") if run.reports.get("hydraulics") else ""
    return [("p", "The river in this model against FEMA's levels of the 100-year flood, section by section, in feet NAVD88. The miles here count along the river of the model and can differ a little from those of the maps:"),
            ("table", [*(["Model"] if ways else []), "River mile", "FEMA's section", "FEMA's level", "This model", "Difference"],
             [[*([x.get("way", "").upper()] if ways else []), f"{x['river_mile']:.2f}", str(x["xs"]), f"{x['fema_ft']:,.1f}", f"{x['model_ft']:,.1f}", f"{x['diff_ft']:+.1f}" if abs(x["diff_ft"]) >= 0.05 else "0.0"] for x in rows]),
            *([("p", said)] if said else [])]


def checked(run) -> list[tuple]:
    """What the engineer has decided or still has to decide, what the checks found, and how many of them passed."""
    from ..gates import Status, who

    def decided(c) -> str:
        so = run.signoffs.get(c.id)
        if c.status == Status.FAIL:
            return "has to be mended"
        if not so:
            return "open"
        if so["decision"] == "reject":
            return f"rejected by {who(so)}"
        return f"approved by {who(so)}" if run.signoffs.approved(c.id, c.value) else f"open (approved by {who(so)}, but it has changed since)"

    every = [("EAP" if st == "eap" else st.capitalize(), c) for st, rep in run.reports.items() for c in rep.checks]
    ask = [[c.headline, decided(c)] for _, c in every if c.status == Status.SIGNOFF]
    found = [[st, c.headline, decided(c)] for st, c in every if c.status in (Status.FAIL, Status.WARN)]
    count = [[st, *(str(sum(1 for s, c in every if s == st and c.status == k)) for k in (Status.PASS, Status.INFO))] for st in dict.fromkeys(st for st, _ in every)]
    good = sum(int(r[1]) for r in count)
    out: list[tuple] = [("p", f"OpenEAP held the inputs and the results of every stage against {len(every)} checks, and {good} of them passed. The rest needs the eye of an engineer. The whole report, with every check, its "
                              "value and its reference, is gate_report.json.")]
    if ask:
        out += [("p", "What the engineer decides:"), ("table", ["To approve or decide", "Decision"], ask)]
    if found:
        out += [("p", "What the checks found:"), ("table", ["Stage", "Finding", "Sign-off"], found)]
    return out + [("p", "Checks by stage:"), ("table", ["Stage", "Passed", "For information"], count)]


def past_the_model(run) -> dict[str, str]:
    """What the table of places says beside those that lie further down than the HEC-RAS model goes, by their name."""
    rep = run.reports.get("hydraulics")
    c = next((c for c in rep.checks if c.id == "hydraulics.structures_past_the_end"), None) if rep else None
    return {} if c is None else dict.fromkeys(c.value["places"], f"further down than the flood was computed: at river mile {c.value['mile']:.1f} {c.value['why']}")


def fact_name(key: str) -> str:
    """What a fact or an input is called in the EAP: as in guided setup where it asks for it, else its key in words."""
    from ..guide.catalog import load_catalog

    if key in FACTS:
        return FACTS[key]
    try:
        return load_catalog().get(key).label
    except KeyError:
        part, _, rest = key.partition(".")
        if part == "cascade_dams" and rest:
            other, _, rest = rest.partition(".")
            return f"Dam {other}: " + ("does it fail too" if rest == "include" else fact_name(rest).lower())
        if numbered := re.fullmatch(r"outlets\.(\d+)\.(\w+)", rest):
            return f"Outlet {int(numbered[1]) + 1}: " + {"crest_elev_ft": "crest elevation", "coefficient": "weir coefficient"}.get(numbered[2], fact_name(numbered[2]).lower())
        words = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", rest or part).replace(".", ", ").split("_")
        words = [w if w.isupper() else w.lower() for w in words]
        if len(words) > 1 and words[-1] in UNITS:
            words = words[:-1]
        said = " ".join("(NAVD88)" if w == "navd88" else w.upper() if w in SHORT else w for w in words)
        return f"{part.upper() if part in SHORT else part.capitalize()}: {said}" if rest else said[:1].upper() + said[1:]


def local_day(when: str) -> str:
    """The day on this computer's clock. OpenEAP stamps what it looks up in universal time, and an evening in Maryland is the next day there."""
    try:
        return datetime.fromisoformat(re.sub("Z$", "+00:00", when)).astimezone().date().isoformat()
    except (ValueError, OverflowError, OSError):
        return when[:10]


def fact_value(v: Any, units: str = "") -> str:
    """A value as a reader wants it: lists by their names or their length, groups of numbers one after the other with their units."""
    if isinstance(v, (list, tuple)):
        if not v:
            return "none"
        return ", ".join(v) if all(isinstance(x, str) for x in v) and len(v) < 9 else f"{len(v)} {'entry' if len(v) == 1 else 'entries'}"
    if isinstance(v, dict) and (isinstance(v.get("features"), list) or v.get("file") and isinstance(v.get("count"), int)):  # shapes, here or in a file beside the project
        return f"{v['count'] if isinstance(v.get('count'), int) else len(v['features']):,} on the map"
    if isinstance(v, dict):
        units = "" if re.search("[,;]", units) else units  # units for several things: nobody knows which belongs to a part that does not say its own
        said = []
        for k, x in sorted(v.items(), key=lambda kv: -kv[1]) if units == "%" and all(isinstance(x, (int, float)) for x in v.values()) else v.items():  # shares: the largest first
            if isinstance(x, (dict, list, tuple)) or x is None:
                continue
            *name, last = str(k).split("_")
            has = bool(name) and last in UNITS
            what = " ".join(name) if has else str(k).replace("_", " ")
            if what not in UNSAID:
                said.append(f"{PARTS.get(what, what)} {fact_value(x, UNITS[last] if has else units)}")
        return ", ".join(said) or f"{len(v)} entries"
    if isinstance(v, str) and re.match(r"\d{4}-\d\d-\d\dT", v):
        return v[:10]
    record = isinstance(v, int) and not units and (v > 1e6 or 1600 < v < 2200)  # the number of a record, or a year
    number = f"{v:,.6g}" if isinstance(v, (int, float)) and not isinstance(v, bool) and not record else str(v)
    return f"{number}{'' if units == '%' else ' '}{units}".strip()


def on_stream(river: Optional[str]) -> str:
    """Where the dam stands, within a sentence. Projects made before OpenEAP read the inventory's codes still have names such as "Tr-Burdine Creek"."""
    name = stream_name(river)
    if name is None:
        return "on a stream without a name on record"
    if name.endswith("(reservoir beside the stream)"):
        return f"beside {name.rsplit(' (', 1)[0]}"
    return f"on {'an' if name.startswith('Unnamed') else 'a'} {name[0].lower()}{name[1:]}" if name.startswith(("Tributary", "Unnamed")) else f"on {name}"


def reservoir_levels(d) -> tuple[list[str], str, str]:
    """(the row about the reservoir in the table of emergency levels, what the engineer is asked to confirm, its value).

    Level 1 begins when an emergency spillway flows: one whose crest stands above the normal pool. Over the crest at the normal pool some water runs after every rain, so that is no sign of trouble. Level 2 begins a foot below the
    top of the dam. A lake that always stands higher than two feet below it would be there after a rain, or on any day, so then it begins halfway."""
    from ..sunny_day import emergency

    crest, normal = d.crest, d.normal_pool_elev_ft
    near = max(crest - 1.0, (normal + crest) / 2) if normal is not None and normal < crest else crest - 1.0
    left = f"{crest - near:.1g} ft"
    ft = lambda x: f"{x:,.1f} ft"  # noqa: E731
    first = emergency(d, usual=False, below_ft=1.0)  # a level that is only usual is none to act on
    at: Optional[float] = first.crest_elev_ft if first else (normal + near) / 2 if normal is not None and normal < near else None
    if first:
        one, why = f"Flow in the emergency spillway (pool above {ft(at)})", f"when the emergency spillway begins to flow, at {ft(at)}"
    elif at is not None:
        one = f"Unusually high flow in the spillway (pool above {ft(at)})"
        why = f"at {ft(at)}, halfway between the normal pool and Level 2, because OpenEAP knows of no emergency spillway above the normal pool"
    else:
        one, why = "Unusually high pool", "when the pool is unusually high"
    row = ["Reservoir level / spillway flow", one, f"Pool within {left} of the dam crest ({ft(near)}) and rising", f"Water flowing over the dam crest ({ft(crest)})"]
    return row, (f"Confirm the reservoir levels at which each emergency level begins. Level 1: {why}. Level 2: at {ft(near)}, {left} below the top of the dam{', halfway between it and the normal pool, which stands close below the top' if near > crest - 1.0 else ''}. Level 3: when water runs over the dam, at {ft(crest)}."), \
        ";".join("" if x is None else f"{x:.1f}" for x in (at, near, crest))


def signs_of_trouble(dam_type: str) -> list[list[str]]:
    """The rows of the table of emergency levels about the dam itself."""
    kind = RIGID.get(dam_type)
    if kind is None:
        return [["Seepage", "New seepage area or increased clear seepage", "Seepage carrying soil particles, or increasing rapidly", "Rapidly increasing muddy flow, boils, or a whirlpool in the reservoir"],
                ["Sinkholes", "Sinkhole observed on or near the dam", "Sinkhole growing, or with seepage", "Rapidly enlarging sinkhole"],
                ["Cracking / movement", "New cracks in the embankment", "Cracks with seepage, or slope slide/slump", "Slide or settlement reducing freeboard; crest breached"],
                ["Earthquake", "Felt earthquake, no visible damage", "Damage observed (cracks, seepage)", "Major damage with uncontrolled release"]]
    crib = kind == "crib"
    return [["Leaks", f"New or stronger leak of clear water through {'the dam' if crib else 'a joint, a crack or a drain'}, or from the ground beside or below the dam", "Leak growing rapidly, or carrying soil",
             "Water breaking out of the dam or from under it, growing by the minute"],
            ["Broken timbers / movement", "Rotten or broken timbers, some rock fill lost", "Rock fill washing out, or a part of the dam bulging or leaning", "A part of the dam giving way"] if crib else
            ["Cracking / movement", "New crack, or a joint that has opened or shifted", "Crack or joint growing with water coming through, or a block that leans or has moved", "A block sliding, tipping or breaking out"],
            ["Footing and ends of the dam", "New washout of soil or rock at the foot of the dam or beside its ends", "Washout that reaches the footing, or water running around an end of the dam",
             "Footing washed out, or the dam settling or tipping"],
            ["Earth banks beside the dam, if any", "New seepage, sinkhole or crack", "Seepage that carries soil, a growing sinkhole, or a slide", "Rapidly increasing muddy flow or sinkhole; bank breached"],
            ["Earthquake", "Felt earthquake, no visible damage", "Damage observed (cracks, leaks, movement)", "Major damage with uncontrolled release"]]


def peaks_at_dam(R) -> dict[str, float]:
    """The largest flow at the dam in each flood of the HEC-RAS results."""
    return {sid: float(min(rows, key=lambda r: r["river_mile"])["peak_flow_cfs"]) for sid, rows in (R.scenarios if R else {}).items() if rows}


def how_far(ms: dict) -> Optional[str]:
    """Down to which mile the dam's failure matters. Further down the storm floods the valley by itself, which nobody can see in tables of depths alone."""
    secs = sorted(ms.get("sections") or [], key=lambda x: x["river_mile"])
    said = []
    for sid, name, rest, none in (("sdf", "In the design flood, the dam's failure raises the water by 1 ft or more", "Further down the storm itself causes the flood on these maps, and the failure adds less than 1 ft to it.",
                                   "In the design flood, the dam's failure raises the water by less than 1 ft everywhere. The storm itself causes the flood on these maps."),
                                  ("sunny_day", "The sunny-day failure raises the stream by 1 ft or more", "Further down, the sunny-day limit on these maps is mostly the stream's everyday water, and the failure adds less than 1 ft to it.",
                                   "The sunny-day failure raises the stream by less than 1 ft everywhere, so its limit on these maps is mostly the stream's everyday water.")):
        got = [(x["river_mile"], x["cases"][sid].get("arrival_hr")) for x in secs if sid in x["cases"]]
        hit = [rm for rm, t in got if t is not None]
        if not hit:
            said += [none] if got else []
            continue
        ends = got[-1][0] - hit[-1] > 0.3
        said.append(f"{name} " + ("only right below the dam." if ends and hit[-1] < 0.05 else f"down to river mile {hit[-1]:g}." if ends else f"along the whole length of the maps, to river mile {got[-1][0]:g}.")
                    + (f" {rest}" if ends else ""))
    return " ".join(said) or None


def _ran(v, summary: dict) -> str:
    """How the floods were really computed, where that is not as the list has it. HEC-RAS was not stable with that, or the sunny-day flood has smaller cells of its own. The plan of a dam in Indiana named 6 seconds, and all of its
    floods had 2. v: the interval or the solver on the list."""
    from ..hec.ras_model import RUNS

    by: dict[Any, list[str]] = {}
    for sid, s in summary.items():
        if isinstance(s, dict) and s.get(v.key) is not None:
            by.setdefault(s[v.key], []).append(RUNS.get(sid, sid).lower())
    if not by or set(by) == {v.value}:
        return ""
    name = lambda x: str((v.choices or {}).get(x, x)) if v.key == "solver" else f"{x:g} {v.units}"  # noqa: E731
    has = name(next(iter(by))) if len(by) == 1 else "; ".join(f"{name(x)} ({', '.join(floods)})" for x, floods in by.items())
    return f"{has}. The list has {name(v.value) if v.key != 'solver' else name(v.value).lower()}" + (", and HEC-RAS was not stable with that" if any("solver" in s for s in summary.values() if isinstance(s, dict)) else "")


def model_rows(run) -> list[list[str]]:
    """The HEC-RAS model behind the maps: its main settings, as the user sees them on the list."""
    from ..hec import level, ras_model, ras_taken, session

    R = run.cache.get("ras")
    if R is None or R.meta.get("run_by") != "OpenEAP":
        return []
    sheet = session.sheet(run, "ras")
    rows: list[list[str]] = [["Program", str(R.meta.get("software", "HEC-RAS"))]]
    if theirs := R.meta.get("changed_by_hand"):
        rows.append(["Changed in HEC-RAS after OpenEAP had made the model. This goes before the settings below", ras_taken.named(theirs)])
    have, summary = {v.key: v for v in sheet.vars}, R.meta.get("summary") or {}
    for k in SHOWN:
        v: Any = have.get(k)
        if v is None or (k == "manning_n" and "n_by" in have and have["n_by"].value == "cover"):
            continue
        if k == ("outlet_slope" if sheet.get("outlet") == "level" else "outlet"):  # one of the two sets the water there
            continue
        if v.zero and v.value == 0:  # no size of its own on the list
            if cell := R.meta.get(k):
                rows.append([v.label, f"{cell:g} {v.units}, picked by OpenEAP"])
            continue
        if k in ("sdf_hours", "sunny_day_hours") and (ran := max((s.get("hours") or 0.0 for sid, s in summary.items() if isinstance(s, dict) and (sid == "sunny_day") == (k == "sunny_day_hours")), default=0.0)) > float(v.value) + 0.5:
            rows.append([v.label, f"{ran:g} {v.units}. OpenEAP made {'it' if k == 'sunny_day_hours' else 'them'} longer than the {v.shown} on the list, because the flood was still moving down the valley"])
            continue
        if k in ("solver", "step_s") and (ran := _ran(v, summary)):
            rows.append([v.label, ran])
            continue
        what = "Kind of model" if k == "method" else v.label
        rows.append([what, f"{v.shown.split(' (fast')[0]}{' ' + v.units if v.units else ''}" + (", set by the engineer" if v.changed and k != "method" else "")])
        if k == "length_mi" and (there := ras_model.last(run).get("fema_miles")):
            whose = "the HEC-RAS model that you gave" if level.whose(run) == level.YOURS else "FEMA's own HEC-RAS model"
            rows.append([f"Where the cross sections, bridges and roughness are those of {whose}", f"mile {there[0]:.1f} to mile {there[1]:.1f}. What stands below about distances and roughness holds for the rest of the river"])
    worst = [s["volume_error_pct"] for s in summary.values() if isinstance(s, dict) and s.get("volume_error_pct") is not None]
    if worst:
        rows.append(["Water lost or made in the computation", f"at most {max(worst):.2f}%"])
    return rows
