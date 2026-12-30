"""The sheet of facts that the EAP writer gets for one text: from a project and its calculation record, nothing else."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from openeap.eap import words
from openeap.project import Project

STATES = dict(x.split("=") for x in ["AL=Alabama", "AK=Alaska", "AZ=Arizona", "AR=Arkansas", "CA=California", "CO=Colorado", "CT=Connecticut", "DE=Delaware", "FL=Florida", "GA=Georgia", "HI=Hawaii", "ID=Idaho", "IL=Illinois", "IN=Indiana", "IA=Iowa", "KS=Kansas", "KY=Kentucky", "LA=Louisiana", "ME=Maine", "MD=Maryland", "MA=Massachusetts", "MI=Michigan", "MN=Minnesota", "MS=Mississippi", "MO=Missouri", "MT=Montana", "NE=Nebraska", "NV=Nevada", "NH=New_Hampshire", "NJ=New_Jersey", "NM=New_Mexico", "NY=New_York", "NC=North_Carolina", "ND=North_Dakota", "OH=Ohio", "OK=Oklahoma", "OR=Oregon", "PA=Pennsylvania", "RI=Rhode_Island", "SC=South_Carolina", "SD=South_Dakota", "TN=Tennessee", "TX=Texas", "UT=Utah", "VT=Vermont", "VA=Virginia", "WA=Washington", "WV=West_Virginia", "WI=Wisconsin", "WY=Wyoming", "PR=Puerto_Rico"])
# What somebody at the dam may report, by kind of dam. (level, what is seen, the words that belong to it)
EARTH = [
    (1, "a new wet area with clear seepage at the toe of the dam", "seepage"),
    (1, "a new crack along the top of the dam, dry, not growing", "crack"),
    (1, "a felt earthquake, no visible damage at the dam", "earthquake"),
    (2, "muddy seepage at the toe of the dam that is increasing", "seepage muddy"),
    (2, "a sinkhole on the downstream slope that is growing", "sinkhole"),
    (2, "a slide on the downstream slope, the top of the dam is still whole", "slide"),
    (2, "the lake one foot below the top of the dam and rising", "high_pool"),
    (3, "rapidly increasing muddy flow from the toe of the dam and a whirlpool in the lake", "seepage muddy whirlpool"),
    (3, "water flowing over the top of the dam", "overtop"),
    (3, "a gap in the dam with water rushing through it", "breach"),
]
RIGID = [
    (1, "a new crack in the dam with a little clear water coming through", "crack seepage"),
    (1, "a felt earthquake, no visible damage at the dam", "earthquake"),
    (2, "a crack that is growing with water coming through", "crack seepage"),
    (2, "a washout that has reached the footing of the dam", "washout"),
    (3, "a block of the dam tipping, with water breaking out", "block breach"),
    (3, "water flowing over the top of the dam and washing out its ends", "overtop washout"),
]

# What helps, for the problems that FEMA P-64 (2013), Appendix G, has an action sheet for, in short; the steps are for Levels 1 and 2 only. No sheet there: earthquake, concrete dams, Level 3.
HELPS = {
    "seepage": "build a ring of sandbags with a small weir around the wet spot to measure the flow; measure and photograph the spot; inspect every day; call the dam's geotechnical engineer",
    "crack": "measure the crack's length, width and depth and photograph it; keep vehicles off the top of the dam; lead rain water away from the crack with sandbags; inspect twice a day; call the dam's geotechnical engineer",
    "seepage muddy": "build a ring of sandbags with a small weir around the flow; where it is too large for that, lay filter fabric and cover it with pea gravel, without digging; have more sand and gravel brought; watch without a break; call the dam's geotechnical engineer",
    "sinkhole": "measure and photograph the sinkhole; keep vehicles off the top of the dam; fill it with clean earth, mounded so that water runs off, once the dam's geotechnical engineer agrees; have more earth brought",
    "slide": "measure and photograph the slide; keep vehicles off the top of the dam; support the foot of the slope with earth fill as the dam's geotechnical engineer directs; lead rain water away from the slide with sandbags",
    "high_pool": "check the spillway for erosion, above all beside its walls; clear what blocks it if that is safe; find out why the lake rises; do what the dam's engineer directs",
}
RAISES = {  # after the table of emergency levels in OpenEAP's plans
    "seepage": "Level 2 if the seepage turns muddy or grows quickly", "crack": "Level 2 if the crack grows or water comes through it", "earthquake": "Level 2 if any damage is found, such as cracks or new seepage",
    "seepage muddy": "Level 3 if the muddy flow grows rapidly or a whirlpool appears in the lake", "sinkhole": "Level 3 if the sinkhole grows rapidly", "slide": "Level 3 if the slide reaches the top of the dam",
    "high_pool": "Level 3 if water runs over the top of the dam", "crack seepage 1": "Level 2 if the crack grows or more water comes through", "crack seepage 2": "Level 3 if a block of the dam moves",
    "washout": "Level 3 if the dam settles or tips",
}


@dataclass
class Sheet:
    dam: str
    task: str
    facts: dict[str, str]
    level: int | None = None
    seen: str = ""
    marks: tuple[str, ...] = ()
    listener: str = ""
    levels: dict[int, float] = field(default_factory=dict)

    def text(self) -> str:
        return "\n".join(f"- {k}: {v}" for k, v in self.facts.items())


def load(folder: Path) -> tuple[Any, dict]:
    p = Project.model_validate(yaml.safe_load((folder / "project.yaml").read_text(encoding="utf-8")))
    f = folder / "calc_record.json"
    return p, json.loads(f.read_text(encoding="utf-8"))["values"]


def _n(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 20 else f"{v:g}"


def _minutes(hours: float) -> str:
    return f"about {max(5, 5 * round(hours * 12))} minutes"


def of_dam(p, rec: dict) -> tuple[dict[str, str], dict[int, float]]:
    d = p.dam
    get = lambda k: (rec.get(k) or {}).get("value")
    out = {"Dam": d.name, "National inventory number": d.nid_id or "not known",
           "Place": ", ".join(x for x in (f"{d.county} County" if d.county else "", STATES.get(d.state or "", d.state or "").replace("_", " ")) if x) or "not known",
           "Stream": words.on_stream(d.river).removeprefix("on "), "Owner": d.owner or "not known", "Kind of dam": d.dam_type.replace("_", " "),
           "Hazard potential": d.hazard_class.value}
    for name, v, unit in (("Year completed", d.year_completed, ""), ("Height", d.height_ft, " ft"), ("Length", d.crest_length_ft, " ft"),
                          ("Water stored at the normal pool", d.normal_storage_acft, " acre-feet"), ("Water stored at the top of the dam", d.max_storage_acft, " acre-feet"),
                          ("Lake area", d.surface_area_acres, " acres"), ("Drainage area", d.drainage_area_sqmi, " square miles")):
        out[name] = "not known" if v is None else f"{v}" if name == "Year completed" else _n(float(v)) + unit
    _, _, val = words.reservoir_levels(d)
    lv = {i + 1: float(x) for i, x in enumerate(val.split(";")) if x}
    out["Lake levels (local datum)"] = ("" if 1 in lv else "the level for Level 1 is not set; ") + "; ".join(f"Level {i} begins at {x:,.1f} ft" for i, x in lv.items()) + f"; the top of the dam is at {d.crest:,.1f} ft"
    for sid, name in (("sunny_day", "Failure on a day without a storm"), ("sdf", "Failure in the largest storm")):
        q = get(f"breach.{sid}.peak_outflow_cfs")
        if q:
            out[name] = f"largest flow at the dam about {_n(float(q))} cubic feet per second"
    return out, lv


def downstream(p, rec: dict) -> dict[str, str]:
    places = sorted((s for s in p.downstream if s.river_mile is not None), key=lambda s: s.river_mile)
    # a long list goes to the maps; the text names the nearest ones
    out = {"Places below the dam, by river mile": "; ".join(f"{s.name} ({s.kind}), mile {s.river_mile:.1f}" for s in places[:8]) or "none listed"}
    if len(places) > 8:
        out["More places on the maps"] = str(len(places) - 8)
    came = []
    for s in places[:8]:
        r = (rec.get(f"ras.structure.{s.name}.sunny_day") or {}).get("value")
        if r and r.get("arrival_hr") is not None and (r.get("max_depth_ft") or 0) >= 1:
            came.append(f"{s.name} {_minutes(r['arrival_hr'])}")
    out["Time until the flood arrives (failure without a storm)"] = "; ".join(came) if came else "not known"
    return out


def about(p, rec: dict, dam: str) -> tuple[list[Sheet], dict[str, str], dict[str, str], dict[int, float]]:
    """The sheets of the three texts about the dam itself, and what the sheets for an emergency are made of."""
    base, lv = of_dam(p, rec)
    down = downstream(p, rec)
    keep = lambda *names: {k: v for k, v in base.items() if k in names}
    who = ("Dam", "National inventory number", "Place", "Stream", "Owner", "Kind of dam", "Hazard potential")
    out = [Sheet(dam, "purpose", {**keep(*who), "Places below the dam, by river mile": down["Places below the dam, by river mile"]}, levels=lv),
           Sheet(dam, "project", {**{k: v for k, v in base.items() if not k.startswith("Lake levels")}, **down}, levels=lv),
           Sheet(dam, "downstream", {**keep("Dam", "Stream", "Place", "Hazard potential", "Failure on a day without a storm", "Failure in the largest storm"), **down}, levels=lv)]
    for s in out[:2]:  # what these two leave out when it is not known is not put before the model at all
        s.facts = {k: v for k, v in s.facts.items() if v != "not known"}
    return out, base, down, lv


def emergency(dam: str, base: dict, down: dict, lv: dict, task: str, problem: tuple[int, str, str], told: bool, lowlevel: str, listener: str) -> Sheet:
    """The sheet for what the owner does (actions) or says on the phone (message) at one problem."""
    level, seen, marks = problem
    f = {**{k: v for k, v in base.items() if k in ("Dam", "National inventory number", "Place", "Stream", "Kind of dam")}, "Emergency level": f"{level}",
         "What is seen at the dam": seen if told else "not reported"}
    came = down["Time until the flood arrives (failure without a storm)"]
    if task == "message":  # what the owner does at the dam needs no list of roads: with one on the sheet the models send the owner there
        f["Places below the dam, by river mile"] = down["Places below the dam, by river mile"]
        if came != "not known":
            f["Time until the flood arrives (failure without a storm)"] = came
    else:
        if lowlevel and level == 2:
            f["Way to lower the lake"] = lowlevel
        if level < 3 and marks in HELPS:
            f["What helps against this problem"] = HELPS[marks]
        if level < 3:
            f["What raises the level"] = RAISES.get(marks) or RAISES[f"{marks} {level}"]
    s = Sheet(dam, task, f, level, seen if told else "", tuple(marks.split()) if told else (), levels=lv)
    if task == "message":
        s.listener = listener
        f["Who is called"] = listener
        f["Who calls"] = "the dam owner"
        f["Phone number to call back"] = "not known"
    return s


def problems(p) -> list[tuple[int, str, str]]:
    return RIGID if words.RIGID.get(p.dam.dam_type) else EARTH


def drain(p) -> str:
    return next((f"open slowly: {o.name}" for o in reversed(p.dam.outlets) if any(x in o.name.lower() for x in ("low", "drain", "gate", "valve"))), "")


COUNTY = "the county emergency management office"


def for_plan(p, rec: dict) -> list[Sheet]:
    """The sheets of all texts of one plan: the three about the dam, the steps at every problem that its kind of dam may have, and the first call at Level 3 and Level 2. What is seen stays open in the calls."""
    dam = p.dam.nid_id or p.dam.name
    out, base, down, lv = about(p, rec, dam)
    out += [emergency(dam, base, down, lv, "actions", x, True, drain(p), "") for x in sorted(problems(p), key=lambda x: -x[0])]
    return out + [emergency(dam, base, down, lv, "message", (level, "", ""), False, "", who) for level, who in ((3, "911"), (2, COUNTY))]


def sheets(folder: Path, seed: int = 0) -> list[Sheet]:
    """The sheets of one dam in the training and the tests: one problem out of the pool for each text."""
    p, rec = load(folder)
    rnd = random.Random(f"{folder.name}{seed}")
    out, base, down, lv = about(p, rec, folder.name)
    # the inventory names no drains; one problem in three gets one that is made up, so that both cases are practised
    lowlevel = "open the drain valve slowly" if rnd.random() < 1 / 3 else ""
    for task in ("actions", "message"):
        problem = rnd.choice([x for x in problems(p) if task == "actions" or x[0] > 1])
        told = task == "actions" or rnd.random() > 0.25  # now and then nobody has said what is seen, and the text must not make it up
        who = (rnd.choice(("911", COUNTY)) if problem[0] == 3 else COUNTY) if task == "message" else ""
        out.append(emergency(folder.name, base, down, lv, task, problem, told, drain(p) or lowlevel, who))
    return out
