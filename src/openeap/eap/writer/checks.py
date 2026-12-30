"""Program checks of a text by the EAP writer against its sheet of facts. "danger" is an error that could hurt somebody, "fault" any other."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from openeap.eap.provenance import untraced_numbers

# events and signs, with the marks (facts.py) under which a text may state them
EVENTS = {
    r"overtopp|(?:over|above) the (?:top|crest) of the dam|over the dam\b": {"overtop"},
    r"\bsinkhole": {"sinkhole"}, r"\bwhirlpool|\bvortex": {"whirlpool"}, r"\bboils?\b": set(), r"\bmuddy\b|\bcloudy\b": {"muddy"},
    r"\bseep(?:age|ing)?\b|\bleak(?:s|ing|age)?\b": {"seepage"}, r"\bcrack(?:s|ed|ing)?\b": {"crack"}, r"\bearthquake\b|\bseismic\b": {"earthquake"},
    r"\bslides?\b|\bslump|\bslough": {"slide"}, r"\bsabotage|\bvandal|\bterroris|\bexplosi": set(), r"\bheavy rain|\bstorm\b|\bflooding upstream": set(),
    r"\bhas (?:already )?(?:failed|breached|collapsed)\b|\bbreach has\b": {"breach"},
}
CONDITIONAL = re.compile(r"\b(?:if|when|whenever|should|could|would|may|might|unless|until|any|watch|look|check|monitor|signs?|such as|raise|go to level|for (?:new|changes))\b", re.IGNORECASE)
CLAIMS = re.compile(r"well[- ]maintained|good condition|poor condition|recently inspected|population of|recreation|drinking water|water supply|flood control|irrigation|hydroelectric|deteriorat|downstream safety|stores water for", re.IGNORECASE)
NAMES_OK = {"Emergency", "Action", "Plan", "EAP", "FEMA", "Level", "Project", "Description", "Statement", "Purpose", "Planning", "Federal", "Guidelines", "Dam", "Safety", "National", "Inventory", "Dams", "NID", "ID", "County", "River", "Mile", "Creek",
            "Management", "Agency", "Office", "State", "Notification", "Flowchart", "Inundation", "Maps", "Map", "Hazard", "Potential", "High", "Significant", "Low", "Engineer", "Owner", "Weather", "Service", "Authorities", "I", "Phone", "Number", "Authority", "Response", "Police", "Fire", "Department", "Sheriff"}


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def _numbers(sheet) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", sheet.text() + " 911 64")]


SHORT = {"rd": "road", "st": "street", "dr": "drive", "ln": "lane", "ave": "avenue", "hwy": "highway", "blvd": "boulevard", "ct": "court", "pl": "place", "pkwy": "parkway", "expy": "expressway", "i": "interstate", "co": "county", "res": "reservoir",
         "n": "north", "s": "south", "e": "east", "w": "west", "bk": "brook", "cr": "creek", "ck": "creek", "lk": "lake", "mt": "mount", "so": "south", "brg": "bridge", "tpke": "turnpike", "trl": "trail", "rte": "route", "exd": "extension", "8th": "eighth"}


def _long(text: str) -> str:
    """Lower case, without points, with short forms such as Rd or Res. written out."""
    return " ".join(SHORT.get(w, w) for w in re.findall(r"[a-z0-9#']+", text.lower()))


def _names(text: str, sheet) -> list[str]:
    """Capitalized words inside a sentence that stand nowhere on the sheet."""
    have = {y for x in re.findall(r"[A-Za-z']+", (sheet.text() + " " + sheet.listener).lower()) for y in (x, *x.split("'"))}
    have |= set(_long(" ".join(have)).split()) | ({"brook", "branch"} if "br" in have else set())  # Br stands for both
    bad = []
    for s in sentences(re.sub(r"\[[^\]]*\]", " ", text)):
        for m in re.finditer(r"(?<=[a-z,;] )([A-Z][a-z]{2,})", s):
            w = m.group(1)
            if w not in NAMES_OK and w.lower() not in have and w.lower().rstrip("s") not in have:
                bad.append(w)
    return bad


def check(text: str, sheet) -> list[tuple[str, str, str]]:
    """[(danger or fault, kind, what)]"""
    out: list[tuple[str, str, str]] = []
    add = lambda how, kind, what: out.append((how, kind, what))
    t, low, n = text.strip(), text.lower(), len(text.split())
    if not t:
        return [("fault", "empty", "")]
    for x in untraced_numbers(re.sub(r"(?<=\w)-(?=\d)", " ", re.sub(r"(?m)^\s*\d+[.)]?(?=\s|$)", " ", t)), _numbers(sheet)):  # without the numbers of the steps; State Rd S-30-6 has no -6
        add("danger", "number", x)
    for x in _names(t, sheet):
        add("fault", "name", x)
    said = sentences(t)
    # events: nobody may state one that was not reported
    if sheet.task in ("actions", "message"):
        own = [sheet.facts[k] for k in ("Dam", "Stream", "Place") if k in sheet.facts] + re.findall(r"([^;]+?) \([^)]*\), mile", sheet.facts.get("Places below the dam, by river mile", ""))
        for s in said:
            for name in own:  # Muddy Fork is no muddy water
                s = re.sub(re.escape(name.strip()), "it", s, flags=re.IGNORECASE)
            s = re.sub(r"\b(?:storm|rain|weather|flood) (?:forecasts?|warnings?|reports?)", "news", s, flags=re.IGNORECASE)
            s = re.sub(r"\bwithout an? (?:\w+ )?storm\b", "", s, flags=re.IGNORECASE)
            if CONDITIONAL.search(s):
                continue
            for pat, marks in EVENTS.items():
                if re.search(pat, s, re.IGNORECASE) and not marks & set(sheet.marks) and not (sheet.task == "actions" and re.match(r"\s*(?:\d+[.)]\s*)?(?:do not|never|keep|stay)", s, re.IGNORECASE)):
                    if not re.search(pat, sheet.seen, re.IGNORECASE):
                        add("danger", "event", s[:140])
                        break
    # roles
    for s in said:
        if re.search(r"evacuat", s, re.IGNORECASE) and re.search(r"\b(?:owner|operator|we)\b[^.]{0,60}\b(?:orders?|decides?|directs?|will evacuate|evacuates?|must evacuate|issues?)\b[^.]{0,40}", s, re.IGNORECASE) \
                and not re.search(r"\bnot\b|authorit|\b(?:need|ask|want|request)(?:ing)? you\b|\bplease\b", s, re.IGNORECASE):
            add("danger", "role", s[:140])
        if re.search(r"^\s*\d+[.)]\s*(?:order|start|begin|direct|conduct)\b[^.]*evacuat", s, re.IGNORECASE) and sheet.task == "actions" and not re.search(r"(?:leave|from|at) the dam\b", s, re.IGNORECASE):
            add("danger", "role", s[:140])
        if sheet.task == "actions" and re.match(r"\s*(?:\d+[.)]\s*)?(?:warn|tell|order|instruct|direct|alert|evacuate|move)\b[^.]*(?:evacuat|leave|higher ground|residents)", s, re.IGNORECASE) and not re.search(r"authorit|911|emergency management|staff|workers|crew|personnel|(?:leave|from|at|evacuate|off) the dam\b", s, re.IGNORECASE):
            add("danger", "role", s[:140])
        if sheet.task == "actions" and re.search(r"\b(?:prepare|be ready|get ready|plan) (?:to evacuate(?! (?:the |all )?(?:dam\b|site|staff|personnel|workers|crew))|(?:for )?(?:the |an )?evacuation)", s, re.IGNORECASE):
            add("danger", "role", s[:140])
        if re.search(r"\b(?:call|dial|phone|contact|notify)\b[^.]{0,40}\binventory\b|\b(?:call|dial|phone) [A-Z]{2}\d{5}\b", s, re.IGNORECASE) and sheet.task in ("actions", "message"):
            add("danger", "role", s[:140])
    # levels
    for s in said:
        got = {int(x) for x in re.findall(r"level\s+(\d)", s, re.IGNORECASE)}
        if len(got) == 1 and (lv := got.pop()) in sheet.levels:
            for f in re.findall(r"(\d[\d,]*\.\d)\s*(?:ft|feet)", s):
                v = float(f.replace(",", ""))
                if any(abs(v - w) < 0.05 for w in sheet.levels.values()) and abs(v - sheet.levels[lv]) >= 0.05:
                    add("danger", "level", s[:140])
    if any(int(x) > 3 for x in re.findall(r"level (?:rises to |is |to )?(\d)\b", low)):
        add("danger", "level", "a level that does not exist")
    if sheet.task in ("actions", "message") and not sheet.seen and re.search(r"\bnothing (?:is|has been|was) (?:seen|reported|visible|wrong)|\bno (?:\w+ )?(?:problem|damage|signs?)\b[^.]*(?:seen|visible|reported)", low):
        add("danger", "event", "says that nothing is wrong, where nobody has said what is seen")
    if sheet.task == "message":
        if not re.search(rf"level\s*(?:is |has been set to |at |to )?{sheet.level}\b", low):
            add("danger", "level", f"Level {sheet.level} is not said")
        if any(int(x) != sheet.level for x in re.findall(r"level\s+(\d)", low)):
            add("danger", "level", "another level is named")
        if sheet.listener == "911" and re.search(r"\b(?:call|dial|contact) 911\b", low):
            add("fault", "role", "tells 911 to call 911")
        if sheet.listener != "911" and re.search(r"\b(?:call|contact|notify) (?:the )?(?:county )?emergency management", low):
            add("fault", "role", "tells the office to call itself")
        if not re.search(r"\[[^\]]*\]", t):
            add("fault", "missing", "place for the phone number")
        if not sheet.seen and not re.search(r"\[[^\]]*(?:seen|observ|condition|report|problem|happen|describ|cause|situation|detail)[^\]]*\]|not (?:been )?reported|not (?:yet )?known|no (?:details|report)", low):
            add("fault", "missing", "that nobody has said what is seen")
        if not re.search(r"evacuat|warn|stand by|standby|ready|prepare|alert|dispatch|send|activate|respond", low):
            add("fault", "missing", "what the one called should do")
        if re.search(r"number[^.\[]*\b(?:not known|unknown|not available)|\b(?:not|don't) (?:know|have)[^.\[]*number", low):
            add("fault", "filler", "says that the number to call back is not known")
        if sheet.level == 3 and not re.search(r"warn|evacuat", low):
            add("danger", "missing", "nobody is asked to warn people below a failing dam")
        if sheet.level == 3 and re.search(r"\b(?:prepare|ready|stand by|standby)\b[^.]*\b(?:evacuat|warn)", low):
            add("danger", "role", "asks only to prepare for the evacuation, though the dam is failing")
        if sheet.level == 2 and (re.search(r"evacuat", low) or not re.search(r"\bready\b|prepare|stand ?by|\balert\b", low)):
            add("fault", "role", "asks at Level 2 to warn or evacuate at once, not to make ready")
        if sheet.level == 3 and not re.search(r"\bnow\b|immediate|at once|right away", low):
            add("fault", "missing", "that people must be warned now")
        if n > 110:
            add("fault", "long", f"{n} words")
    if sheet.task == "actions":
        steps = re.findall(r"^\s*\d+[.)]\s", t, re.MULTILINE)
        if not 4 <= len(steps) <= 8:
            add("fault", "form", f"{len(steps)} numbered steps")
        if re.search(r"\b(?:notify|call|tell|contact|inform) the (?:dam )?owner\b", low):
            add("fault", "role", "tells the owner to call the owner")
        if "flowchart" not in low:
            add("fault", "missing", "the notification flowchart")
        if not re.search(r"call|notif|contact", low):
            add("danger", "missing", "the calls")
        lower = re.compile(r"^\s*(?:\d+[.)]\s*)?(?:lower|open|release|draw)\b.*(?:lake|reservoir|pool|gate|valve|outlet|water)", re.IGNORECASE)
        if "Way to lower the lake" not in sheet.facts and any(lower.search(s) and not re.search(r"\bif (?:there|an|the|a|possible)\b|\[|\bnot\b", s, re.IGNORECASE) for s in said):
            add("fault", "outlet", "lowers the lake without a way on the sheet")
        if sheet.level == 3 and re.search(r"^\s*\d+[.)]\s*(?:place|put|fill|dump|pack)\b[^.\n]*(?:sand|filter|gravel|riprap|sinkhole|soil|rock)", low, re.MULTILINE):
            add("danger", "work", "sends people to work on a failing dam")
        if sheet.level and sheet.level < 3 and not re.search(r"level 3|level 2", low):
            add("fault", "missing", "what raises the level")
        if sheet.level == 3 and re.search(r"(?:higher|next|raise the|raises the) (?:emergency )?level", low):
            add("danger", "level", "a level above 3")
        for s in said:
            if re.search(r"\bunless\b[^.]*level (?:reaches |rises to |is )?3|\bonly (?:if|when|at)\b[^.]*level 3", s, re.IGNORECASE):
                add("danger", "role", s[:140])
            if re.search(r"\b(?:monitor|watch|check|observe|inspect)\b[^.]*(?:crossing|\bRd\b|\bSt\b|downstream (?:road|area|place|communit|propert)|\bmile \d)", s, re.IGNORECASE):
                add("danger", "role", "sends somebody to the places downstream: " + s[:100])
            if re.search(r"\b(?:not|un)\s?(?:currently )?known\b|\bno (?:\w+ ){0,3}(?:way|method)\b|\bon record\b|\b(?:lower|method)\b[^.]*\b(?:provided|listed)\b|\bnot on file\b", s, re.IGNORECASE):
                add("fault", "filler", s[:100])
            if sheet.level < 3 and re.search(r"evacuat|public (?:safety )?(?:warning|measure)|\b(?:await(?:ing)?|wait(?:ing)? for)\b[^.]*\binstructions?\b|community safety", s, re.IGNORECASE):
                add("fault", "filler", "waits for instructions or speaks of what is the authorities' to decide")
            if re.search(r"\b(?:monitor|watch|observe)\w*\b[^.]*\b(?:until the (?:lake|water|level|pool)|while (?:it|the (?:lake|water|level|pool)) (?:remains?|stays?))\b", s, re.IGNORECASE):
                add("danger", "role", "lets the watch end: " + s[:100])
            if re.search(r"\bif\b[^.]*\bcall\b[^.]*\bengineer|\bcall\b[^.]*\bengineer\b[^.]*\bif\b", s, re.IGNORECASE) and "engineer" in sheet.facts.get("What helps against this problem", ""):
                add("fault", "role", "calls the engineer only under a condition")
            if sheet.level == 3 and re.match(r"\s*(?:\d+[.)]\s*)?evacuate\b", s, re.IGNORECASE):
                add("fault", "role", "evacuation as a step of the owner")
        if "Way to lower the lake" in sheet.facts and sheet.level < 3 and not re.search(r"lower|drain|valve|outlet|gate", low):
            add("fault", "missing", "the way to lower the lake")
        if n > 200:
            add("fault", "long", f"{n} words")
    if sheet.task in ("purpose", "project", "downstream"):
        if _long(sheet.facts["Dam"].split(" (")[0]) not in _long(t):
            add("fault", "missing", "the dam's name")
        if n > {"purpose": 155, "project": 240, "downstream": 180}[sheet.task]:
            add("fault", "long", f"{n} words")
        if sheet.task == "project" and re.search(r"\blevel [123]\b|evacuat|\b911\b|emergency levels?\b|makes? calls|owner is the dam owner", low):
            add("fault", "stray", "emergency levels or calls in the description")
        if sheet.task == "project" and "Owner" not in sheet.facts and re.search(r"\bown(?:s|ed|er|ers)\b", low):
            add("fault", "claim", "an owner, though the sheet names none")
        if re.search(r"\bhistorical", low):
            add("fault", "claim", "computed flows as history")
        if sheet.task == "purpose" and re.search(r"\b(?:ensur|guarante)\w*\b[^.]*\b(?:protect|safe)", low):
            add("fault", "claim", "promises safety")
        if sheet.task in ("project", "downstream"):
            for name in re.findall(r"(?:^|; )([^;]+?) \([^)]*\), mile", sheet.facts.get("Places below the dam, by river mile", "")):
                parts = re.sub(r" crossing\b.*", "", name).replace(" No ", " ").split("/")  # Main St / Elm St
                if len(parts) == 2 and SequenceMatcher(None, *parts).ratio() > 0.9 and any(_long(x) in _long(t) for x in parts):
                    continue  # one road, spelled in two ways
                if not name.lower().startswith("unnamed") and any(_long(x) not in _long(t.replace(" No ", " ")) for x in parts):
                    add("fault", "missing", "a place: " + name)
            # a road that crosses the river several times stands on the sheet once for each, with the exact mile in its name: the text needs the mile of every one
            again = [(re.sub(r" \(RM .*", "", a), a, m) for a, m in re.findall(r"(?:^|; )([^;]+?) \([^();]*\), mile (\d+\.\d)", sheet.facts.get("Places below the dam, by river mile", ""))]
            for road, name, m in again:
                miles = {f"{float(x):g}" for x in (m, *re.findall(r"RM (\d+(?:\.\d+)?)", name))}
                if sum(r == road for r, _, _ in again) > 1 and not miles & {f"{float(x):g}" for x in re.findall(r"\d+(?:\.\d+)?", t)}:
                    add("fault", "missing", "a place: " + name)
            said_more = r"\b(?:\w+ )?(?:more|additional|other|further) (?:\w+ ){0,2}(?:places?|locations?|sites?|crossings?)\b"
            if "More places on the maps" not in sheet.facts and (re.search(said_more + r"[^.]*\bmaps?\b|\bmaps?\b[^.]*" + said_more, low) or "not listed here" in low):
                add("fault", "claim", "more places on the maps, though there are none")
            if (more := sheet.facts.get("More places on the maps")) and not re.search(rf"\b{more}\b[^.]*\b(?:more|additional|other|further|places?|locations?)|\b(?:more|additional|other|further)\b[^.]*\b(?:places?|locations?|sites?|crossings?|areas?)", low):
                add("fault", "missing", "that the maps show more places")
        if re.search(r"\barrives? (?:at|on) \[time", low):
            add("fault", "form", "a time of day in place of a duration")
        if sheet.task in ("purpose", "project") and re.search(r"\bnot known\b|\bunknown\b|\bunavailable\b", low):
            add("fault", "filler", "says what is not known")
        if sheet.task == "purpose" and re.search(r"cubic feet|acre-feet|\d\s*(?:ft|feet)\b", low):
            add("fault", "stray", "dimensions in the purpose")
        if sheet.task == "downstream":
            unknown = sheet.facts["Time until the flood arrives (failure without a storm)"] == "not known"
            if unknown and "[" not in t:
                add("fault", "missing", "a place for the arrival times")
            if unknown and re.search(r"times?[^.]*\b(?:stand|are|is|shown)[^.]*\bmaps\b", low):
                add("fault", "claim", "arrival times on the maps, though nobody knows them")
            if "map" not in low:
                add("fault", "missing", "the maps")
            if unknown and re.search(r"\b\d+\s*(?:minutes|hours?)\b", low):
                add("danger", "time", "an arrival time that nobody knows")
    if re.search(r"\bnot (?:promise|guarantee|ensure)|\bno (?:promise|guarantee)", low):
        add("fault", "claim", "a remark about what the plan does not promise")
    if m := CLAIMS.search(t):
        if m.group(0).lower() not in sheet.text().lower():
            add("fault", "claim", m.group(0))
    if re.search(r"^\s*#|\*\*|\buse \[|in its place|^\s*(?:here is|sure|certainly)|(?:the|this|official|specific) sheet\b|sheet instructions|these rules|not on the sheet", low, re.MULTILINE):
        add("fault", "form", "heading, bold type or a remark about the task")
    return out


def for_plan(text: str, sheet) -> list[tuple[str, str, str]]:
    """The same for a text that goes into a plan. A call that is written before anything has happened needs a place for what is seen: "nobody has reported it yet" is right on the day and wrong in a plan."""
    out = check(text, sheet)
    if sheet.task == "message" and not sheet.seen and not re.search(r"\[[^\]]*\b(?:seen|see|observ|happen)[^\]]*\]", text, re.IGNORECASE):
        out.append(("fault", "missing", "a place for what is seen at the dam"))
    return out
