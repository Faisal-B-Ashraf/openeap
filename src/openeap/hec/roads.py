"""Roads and railroads across the valley below the dam, and what the flood finds at each one.

Lidar shows the bank a road stands on, and seldom what is under it: a culvert, a bridge, or debris that has closed either. The choice matters. A closed
bank makes a pond above the road and a later, lower flood below it; an open one lets more water through sooner. No map or service knows which it
will be, so OpenEAP asks: once for all roads, or road by road, with the culvert, bridge or gate the engineer knows of.

This file measures the banks, asks, and decides what stands at each road. road_ground.py shapes the terrain accordingly, road_files.py writes the structures
for HEC-RAS.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..plain import read_kept, write_text
from . import banks, own_ground
from . import survey as surveyed
from .hms_model import HecError
from .settings import Sheet, Var

FT_PER_MI = 5280.0
SURVEY = 8  # counts up when the banks are measured another way
LEAST_FT = 3.0  # a lower bank holds nothing back
UNNAMED_FT = 6.0  # a bank that no map names has to be this high to be asked about
APART_FT = 150.0  # two lanes of one road
SELDOM_FT = 100.0  # debris seldom closes a wider opening
DROWNS = 0.5  # a closed road matters to the breach itself when it holds water higher than this share of the pool above the bottom of the breach
GROUP = "Roads and railroads across the valley"

ALL = {"blocked": "Blocked: debris closes every culvert and bridge, so water only gets past by running over the road",
       "bridges": "Bridges open, culverts blocked",
       "open": "Open: every culvert and bridge lets the flood through",
       "both": "Both: run it blocked, run it open, and keep the worse of the two at every place",
       "each": "Road by road: choose for each one, and enter the culvert, bridge, weir or gate where I know it"}
ONE = {"blocked": "Blocked", "open": "Open", "structure": "Culvert, bridge or other structure: I enter it", "both": "Both: run it blocked, run it open, and keep the worse"}

# shape: HEC-RAS's number; chart, scale: FHWA's inlet type (HEC-RAS Hydraulic Reference Manual, table 6-6); ke: entrance loss (tables 6-3 to 6-5)
CULVERTS = {
    "box": dict(label="Box culvert", shape=2, chart=8, scale=1, n=0.013, ke=0.4),
    "pipe": dict(label="Round concrete pipe", shape=1, chart=1, scale=1, n=0.013, ke=0.5),
    "metal_pipe": dict(label="Round corrugated metal pipe", shape=1, chart=2, scale=1, n=0.024, ke=0.5),
    "pipe_arch": dict(label="Corrugated metal pipe arch", shape=3, chart=34, scale=1, n=0.024, ke=0.5),
    "ellipse": dict(label="Elliptical concrete pipe", shape=4, chart=29, scale=1, n=0.013, ke=0.5),
    "arch": dict(label="Concrete arch with an open bottom (ConSpan type)", shape=9, chart=60, scale=1, n=0.013, ke=0.5),
}
KINDS = {**{k: v["label"] for k, v in CULVERTS.items()}, "bridge": "Bridge", "weir": "Low spot in the road that water runs over (weir, ford)", "gate": "Gates", "curve": "My own rating curve"}
GAP = {"opening": "An opening down to the streambed, with nothing above it"}  # what an open one is until the engineer says more

# What dam safety offices say about blocked openings below a dam. Shown beside the question; the choice stays the engineer's.
STATE_SAYS = {
    "MD": ("Maryland's breach guidance (working draft of October 5, 2026, section 4.1.5): within 1,000 ft of the dam a culvert of up to 36 inches counts as fully blocked and a larger one "
           "as half blocked; farther down one of up to 36 inches counts as half blocked and a larger one as it is now. Its simplified method blocks every culvert. Anything else needs an "
           "engineering analysis.", "https://mde.maryland.gov/programs/water/DamSafety/Pages/dambreakguidelines.aspx"),
    "NY": ("New York's hazard classification guidance (draft TOGS 3.1.5, section IV.C) generally takes bridges and culverts to work as designed, not blocked by debris or ice.",
           "https://extapps.dec.ny.gov/docs/water_pdf/togs315.pdf"),
}


@dataclass
class Road:
    """A bank across the valley. Levels are on the terrain's datum."""
    key: str
    name: str
    kind: str  # road | railroad | bank (one that no map names) | dam (another one on the stream, other_dams.py) | weir (a low dam of FEMA's model, their_model.low_dams)
    s: float  # where the river passes it, feet below the dam
    at: tuple[float, float]
    angle: float  # of the valley there
    height: float  # over the valley floor on both sides
    level: float  # of the bank's top beside the opening
    bed: float  # the stream's bed
    over: float = math.nan  # the level at which water first runs over it when its opening is closed
    low_ft: float = 0.0  # how far from the stream that is, + to the left looking downstream
    gap: float = 0.0  # width of the opening that the lidar shows
    bridges: list[dict] = field(default_factory=list)  # what the National Bridge Inventory has, see downstream.opening_on_record
    real: bool = False  # it has more than a small culvert: a bridge on record, a railroad, or a large stream
    crest: list[tuple[float, float]] = field(default_factory=list)  # from left to right looking downstream, on into the valley sides
    mid: int = 0  # the number of the point at the stream
    dam: Optional[dict] = None  # of another dam: its key in cascade.py, and the water behind it that the lidar shows

    @property
    def mile(self) -> float:
        return round(self.s / FT_PER_MI, 2)

    @property
    def record(self) -> Optional[dict]:
        """The longest bridge on record here (the two lanes of a highway have one each)."""
        return max(self.bridges, key=lambda b: b.get("length_ft") or 0.0, default=None)


def key_of(name: str, taken: set[str]) -> str:
    """A name for the variables of a road, the same whenever the road is found again: from its own name, with a number when the river passes it twice."""
    t = re.sub(r"\b(rail crossing|crossing|bridge)\b|\(RM [\d.]+\)", "", name, flags=re.I).split(" / ")[0]
    t = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")[:28].strip("_") or "road"
    k, n = t, 2
    while k in taken:
        k, n = f"{t}_{n}", n + 1
    taken.add(k)
    return k


def survey(gr, river: np.ndarray, secs: list[dict], crossings: list[dict], to, area_at, first: float, end: float) -> tuple[list[Road], list[dict]]:
    """The banks across the river from `first` to `end` feet below the dam: those of the roads and railroads on the map, then any other one of UNNAMED_FT or more. And the roads that have
    none there: they cross on a long bridge or lie on the valley floor. to: from longitude and latitude; area_at: square miles draining to the river at a mile."""
    from shapely.geometry import LineString, Point

    from . import ras_cover, ras_scene
    from .ras1d import Valley

    v = Valley(river, ras_cover.channel_line(gr, river), secs, gr, 0.3, 0.0)
    line, out, none, taken = LineString(river), [], [], set()
    places = sorted(((float(line.project(Point(to.transform(c["longitude"], c["latitude"])))), c) for c in crossings), key=lambda x: x[0])
    ours = lambda b: float(line.project(Point(b.line[b.at]))) - ras_scene.BANK_SLOPE * b.height < first  # on the dam's own face or at its toe  # noqa: E731
    near = lambda p: any(np.hypot(*(p - np.array(r.at))) < APART_FT for r in out)  # noqa: E731
    for s, c in places:
        if not first < s < end:
            continue
        course = np.column_stack(to.transform(*np.array(c["line"], float).T)) if len(c.get("line") or []) > 1 else None
        got, why = banks.find(gr, v, s, LEAST_FT, course)
        rail = c.get("kind", "").startswith("railroad")
        if got is None:
            if "at the dam" not in (c.get("note") or ""):  # that one can be the road on the dam itself, a little off on the map
                none.append({"name": plain_name(c["name"], rail), "mile": round(s / FT_PER_MI, 2), "why": why})
            continue
        if near(got.line[got.at]) or ours(got):
            continue
        bridges = list(c.get("bridges") or [])
        real = rail or bool(bridges) or "NBI bridge" in (c.get("note") or "") or area_at(s / FT_PER_MI) >= ras_scene.BIG_STREAM_SQMI
        out.append(_road(v, key_of(c["name"], taken), plain_name(c["name"], rail), "railroad" if rail else "road", s, got, bridges, real))
    # Where no road is on the map there is no bridge that could be closed, so a bank with an opening stays as the lidar shows it.
    same = lambda p: near(p) or any(LineString(r.crest).distance(Point(p)) < APART_FT / 2 for r in out)  # noqa: E731
    for mile, _ in ras_scene.blocked(gr, river, UNNAMED_FT):
        s = mile * FT_PER_MI
        got = banks.find(gr, v, s, UNNAMED_FT)[0] if first < s < end and not same(v.stream_at(s)[0]) else None
        if got is None or got.gap > 0 or same(got.line[got.at]) or ours(got):
            continue
        out.append(_road(v, key_of(f"bank at mile {mile:g}", taken), "Bank that the road map does not name", "bank", s, got, [], area_at(mile) >= ras_scene.BIG_STREAM_SQMI))
    kept = []
    for r in sorted(out, key=lambda r: -r.height):  # the river can meet one bank twice
        if not any(LineString(r.crest).distance(Point(k.at)) < APART_FT / 2 and LineString(k.crest).distance(Point(r.at)) < APART_FT / 2 for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.s), none


def plain_name(name: str, rail: bool = False) -> str:
    """The road's name without what the survey of crossings adds to it."""
    t = re.sub(r"\s*\((RM|river mile) [\d.]+\)|\s+(rail )?crossing\b", "", name, flags=re.I).strip()
    return "Railroad" if rail and t.lower() in ("", "rail", "railroad", "railroad rail") else t or "Road without a name"


def _road(v, key: str, name: str, kind: str, s: float, b: banks.Bank, bridges: list[dict], real: bool) -> Road:
    from shapely.geometry import LineString, Point

    from .road_ground import lowest

    p = b.line[b.at]
    there = float(LineString(v.river).project(Point(p)))
    r = Road(key, name, kind, round(there if abs(there - s) < 400.0 else s, 1), (float(p[0]), float(p[1])), b.angle, round(b.height, 1), round(b.level, 2), round(b.bed, 2), gap=b.gap,
             bridges=bridges, real=real, crest=[(round(float(x), 1), round(float(y), 1)) for x, y in b.line], mid=b.at)
    r.over, r.low_ft = lowest(v.ground, r, *(float(np.interp(s, v.k, v.half[side])) for side in ("left", "right")))
    return r


# ------------------------------------------------------------------ the questions


def _store(run) -> Path:
    from .ras_scene import folder

    return folder(run) / "roads.json"


def measured(run, reach, v: dict, http=None, say=lambda s: None) -> Optional[list[Road]]:
    """The banks below the dam as the lidar shows them, on the project's elevations, kept on disk. http: ras_scene.NO_FETCH to look only at a terrain that is here already; then
    None when it is not."""
    from . import other_dams
    from . import ras_scene as S

    if v.get("datum_offset_ft") is None:
        return None
    rows, dams = reach.within(reach.crossings, float(v["length_mi"])), other_dams.below(run, float(v["length_mi"]))
    key = hashlib.sha256(json.dumps([SURVEY, rows, *([other_dams.identity(dams)] if dams else []), reach.dam_lonlat, *(v[k] for k in ("epsg", "datum_offset_ft", "length_mi", "margin_ft", "terrain_ft", "terrain_file", "toe_ft")),
                                     *([v.get("terrain_use"), own] if (own := own_ground.mark(run, v)) else []), *([given] if (given := surveyed.mark(run, v)) else [])], default=str).encode()).hexdigest()[:16]
    try:
        old = json.loads(_store(run).read_text(encoding="utf-8"))
        if old["key"] == key:
            return [Road(**{**r, "at": tuple(r["at"]), "crest": [tuple(q) for q in r["crest"]]}) for r in old["roads"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        to, off = S.projection(int(v["epsg"])), float(v["datum_offset_ft"])
        way = S.valley_of(run, reach, v, to)
        gr, *_, way = S.dam_in_ground(run, reach, way, to, int(v["epsg"]), off, float(v["toe_ft"]), v, http, say, [])
    except (HecError, ValueError):
        if http is S.NO_FETCH:
            return None
        raise
    ends = float(v["toe_ft"]), float(way.secs[-1]["station_ft"])
    out, none = survey(gr, way.river, way.secs, rows, to, reach.area_at, *ends)
    out, gone = other_dams.among(gr, way, dams, to, out, *ends) if dams else (out, [])
    for r in out:
        r.level, r.over, r.bed = (round(x - off, 2) for x in (r.level, r.over, r.bed))
        if r.dam and r.dam["water"] is not None:
            r.dam["water"] = round(r.dam["water"] - off, 2)
    _store(run).parent.mkdir(parents=True, exist_ok=True)
    write_text(_store(run), json.dumps({"key": key, "roads": [asdict(r) for r in out], "none": none, "dams_not_found": gone}))
    return out


def not_found(run) -> list[dict]:
    """The other dams that the lidar did not show when the banks were measured, and why."""
    return read_kept(_store(run), {}).get("dams_not_found") or []


def waiting(sheet: Sheet) -> bool:
    """Whether the banks have to be measured before the roads can be asked about. Nothing can be measured while the list lacks what ties the project's elevations to the lidar's."""
    return any(x.key == "roads_wait" for x in sheet.vars) and sheet.get("datum_offset_ft") is not None


def one_by_one(sheet: Sheet) -> list[tuple[Var, list[Var]]]:
    """Each road's question with the variables of what is under it."""
    out: list[tuple[Var, list[Var]]] = []
    for x in sheet.vars:
        if x.key.startswith("road_"):
            if x.link:
                out.append((x, []))
            else:
                out[-1][1].append(x)
    return out


def measure(run, say=lambda s: None, http=None) -> list[Road]:
    """Get the lidar of the valley where it is not here yet, and measure the banks."""
    from .ras_scene import Reach
    from .ras_settings import ras

    out = measured(run, Reach.of(run), ras(run).values(), http, say) or []
    say(f"{len(out) or 'No'} bank{'' if len(out) < 2 else 's'} across the valley can hold the flood back")
    return out


def about(r: Road) -> str:
    """What is known about a road, in a sentence or two."""
    where = f", {abs(r.low_ft):,.0f} ft to the {'left' if r.low_ft > 0 else 'right'} of the stream looking downstream" if abs(r.low_ft) > max(r.gap, 100.0) else ""
    t = f"The bank stands {r.height:.0f} ft above the valley floor, and water first runs over it at {r.over:,.1f} ft, {r.over - r.bed:.0f} ft above the streambed{where}. "
    b = r.record
    if b:
        size = f"{b['length_ft']:,.0f} ft long" if b.get("length_ft") else "of unknown length"
        t += (f"National Bridge Inventory: a culvert {size} with {max(b.get('spans') or 1, 1)} barrel{'s' if (b.get('spans') or 1) > 1 else ''}. " if b.get("culvert") else
              f"National Bridge Inventory: a bridge {size} with {max(b.get('spans') or 1, 1)} span{'s' if (b.get('spans') or 1) > 1 else ''}. ")
    elif r.real:
        t += "It crosses a stream large enough for a bridge, but no public record gives its size. " if r.kind != "railroad" else "Railroad bridges are in no public record. "
    elif r.kind == "road":
        t += "No bridge is on record, so what is under it is shorter than 20 ft along the road, or on a private road. "
    if not r.gap:
        return t + "The lidar shows the bank as solid, which it does over every culvert."
    return t + f"The lidar shows an opening {r.gap:.0f} ft wide." + (" Debris seldom closes one that wide, so Open or the bridge itself comes closer to what the flood will find. Blocked is the worst case for "
                                                                    "what lies above the road." if r.gap >= SELDOM_FT else "")


def no_room(r: Road, v: dict) -> str:
    """What to know about a road so close to the dam that the model has no place for its bank. Empty where it has one."""
    from .ras1d import CLEAR_FT
    from .ras_scene import ROOM_CELLS

    flat, gap, cells = v.get("method") == "2d", r.s - float(v["toe_ft"]), ROOM_CELLS[False][0]
    if gap > (cells * float(v["cell_ft"]) if flat else CLEAR_FT):
        return ""
    fits = math.floor(gap / cells / 5 - 0.01) * 5
    what = f"cells of {float(v['cell_ft']):g} ft" if flat else "a 1D model"
    return (f" It stands only {gap:.0f} ft below the foot of the dam, too close for {what}. So whatever is chosen here, the water runs through its bank as if the road were open. That makes the "
            "flood below it larger rather than smaller." + (f" Cells of {fits:g} ft have room for it (“Cell size”)." if flat and fits >= 20 else ""))


def drowns(r: Road, run) -> str:
    """What to know about a road whose closed bank would hold the breach flood against the dam. Empty for every other."""
    bottom, pool = run.project.breach_bottom, run.project.dam.normal_pool_elev_ft
    if pool is None or r.over - bottom < DROWNS * (pool - bottom):
        return ""
    return (f"{r.name}, {r.s:,.0f} ft below the dam, holds water up to {r.over - bottom:.0f} ft above the bottom of the breach when it is closed, and the pool stands {pool - bottom:.0f} ft above it. The flood then "
            "ponds against the dam, the breach lets out less than it can, and the maps show less below the road. HEC-RAS lets the bank stand whatever runs over it. Running both is the safe answer there. ")


def without_bank(run) -> str:
    """The roads on the map that nothing in the model stands for, in a sentence, once they are looked for in the lidar."""
    try:
        none = json.loads(_store(run).read_text(encoding="utf-8"))["none"]
    except (OSError, ValueError, KeyError):
        return ""
    if not none:
        return ""
    names = ", ".join(f"{x['name']} (mile {x['mile']:g})" for x in none[:6]) + (f" and {len(none) - 6} more" if len(none) > 6 else "")
    one = len(none) == 1
    return (f"At {'one crossing' if one else f'{len(none)} crossings'} the lidar shows no road bank across the valley: {names}. The road{' is' if one else 's are'} on a long bridge there or "
            f"lie{'s' if one else ''} on the valley floor, so nothing in the model holds the water back at {'it' if one else 'them'}.")


def photo(lon: float, lat: float) -> str:
    return f"https://www.google.com/maps/@?api=1&map_action=map&center={lat:.6f}%2C{lon:.6f}&zoom=19&basemap=satellite"


def from_above(epsg: int, at) -> str:
    """The place on satellite imagery, where a culvert or bridge can often be seen."""
    from pyproj import Transformer

    return photo(*Transformer.from_crs(int(epsg), 4326, always_xy=True).transform(*at))


def stream_ft(run, reach, r: Road) -> float:
    from .ras_cover import bankfull_width_ft

    return float(round(bankfull_width_ft(reach.area_at(r.mile))))


def add(s: Sheet, run, reach, one: bool) -> None:
    """The question about the roads, and with "road by road" one for each bank and the variables of the structures. The other dams on the stream come first."""
    from . import other_dams
    from .ras_scene import NO_FETCH

    own, v = s._own, s.values()
    if "roads" not in own and "culverts" in own:  # what a project of an older OpenEAP says
        own["roads"] = {"closed": "blocked"}.get(own["culverts"], own["culverts"])
    rows = measured(run, reach, v, NO_FETCH)
    other_dams.add(s, run, rows or [])
    rows = None if rows is None else [r for r in rows if r.kind != other_dams.KIND]
    s.group = GROUP
    n = len(reach.within(reach.crossings, float(v["length_mi"])))
    if not reach.roads_known:
        s.add("without_roads", "The roads below the dam are not known, because their look-up failed. Go on without them?", None, "Better look them up again first, with \"Refresh research\" in the guided setup or "
              "`openeap research`. Without them OpenEAP sees only the banks that the lidar shows. It has no names for them, and where the lidar shows an opening in a bank it can't tell a bridge that debris may close, "
              "so the opening stays. The plan then names no flooded road either.", kind="choice", choices={"go_on": "Go on without them"}, ask=True)
    none = "No road or railroad on the map crosses the river in the modeled reach." if reach.roads_known else "The roads below the dam are not known, because their look-up failed."
    if rows is not None and not rows:
        s.add("roads", "Bridges and culverts under the roads", "none of the roads stands on a bank" if n else "no road crosses" if reach.roads_known else "none found", without_bank(run) or
              f"{none} The lidar shows no bank across the valley that could hold the flood back.", kind="note")
        return
    if rows is None and not n and "roads" not in own:
        s.add("roads_wait", "Banks across the valley", "after a look at the lidar", f"{none} The lidar may still show a bank that no map names. OpenEAP looks for one before the run, and asks only if there is one.", kind="note")
        return
    state = STATE_SAYS.get((run.project.dam.state or "").upper(), ("", ""))[0]
    high = sorted(rows or [], key=lambda r: r.over - r.bed, reverse=True)
    told = ((f"{len(rows)} banks across the valley can hold the flood back: " if len(rows) > 1 else "One bank across the valley can hold the flood back: ")
            + ", ".join(f"{r.name} (mile {r.mile:g}, {r.over - r.bed:.0f} ft above the stream)" for r in high[:4]) + (f" and {len(rows) - 4} lower ones" if len(rows) > 4 else "") + ". "
            + (without_bank(run) + " ").lstrip() + next((d for r in rows for d in [drowns(r, run)] if d and not no_room(r, v)), "") if rows else
            f"{n} roads and railroads cross the river below the dam. " if n > 1 else "One road or railroad crosses the river below the dam. " if n else f"{none} ")
    way = s.add("roads", "What does the flood find at the roads: are the bridges and culverts open or blocked?", "blocked", told + "Nobody can tell beforehand whether trees, cars and sheds in the "
                "flood close what is under a road. Blocked makes the water deeper above it, and the flood later and lower below it. Open sends more water down the valley, sooner. Which one is "
                "worse depends on where the people are, so running both is the full answer." + (" " + state if state else ""), kind="choice", choices=ALL, ask=True)
    if way in ("open", "bridges", "both"):
        s.add("opening_ft", "Width of an open one", 0.0, "0 makes each as wide as the National Bridge Inventory says, or else as the stream beside it (20 to 200 ft, from the lidar). Enter a width to use it "
              "for all of them.", units="ft", low=0, high=2000)
    if way != "each":
        return
    if rows is None:
        s.add("roads_wait", "The roads, one by one", "after they are measured", "OpenEAP measures each road's bank in the lidar before it asks about it.", kind="note")
        return
    for r in rows:
        k = f"road_{r.key}"
        choice = s.add(k, f"{r.name}, river mile {r.mile:g}: what does the flood find there?", "blocked", about(r) + (no_room(r, v) or f" {drowns(r, run)}".rstrip()), kind="choice", choices=ONE, ask=True, link=from_above(v["epsg"], r.at))
        if choice in ("structure", "both", "open"):
            _structure(s, k, r, run, reach, choice)


def _structure(s: Sheet, k: str, r: Road, run, reach, choice: str) -> None:
    """The variables of what is under one road. Everything is filled in: from the National Bridge Inventory where it has the bridge, else with a guess that the report calls one."""
    b, stream = r.record, stream_ft(run, reach, r)
    deep = max(r.level - r.bed, LEAST_FT)  # the road beside the stream, not a low place further along it
    nbi, guess = "National Bridge Inventory.", "OpenEAP's guess; enter the real one if you have it."
    known = {"source": "National Bridge Inventory"}
    assumed = {"source": "assumed"}
    spans = max((b or {}).get("spans") or 1, 1)
    if choice == "both":
        like = s.add(f"{k}_kind", f"{r.name}: what is there when it is open", "opening", "The model of the blocked road is run as well. Enter the culvert or bridge if you know it.", kind="choice",
                     choices={**GAP, **KINDS}, **assumed)
    if choice == "open" or (choice == "both" and like == "opening"):
        w = _open_width(r, stream)
        s.add(f"{k}_width_ft", f"{r.name}: width of the opening", w, nbi if b and b.get("length_ft") else "As wide as the lidar shows it." if r.gap else "As wide as the stream there.", units="ft", low=1, high=5000,
              **(known if b and b.get("length_ft") else assumed))
        return
    kind = like if choice == "both" else s.add(f"{k}_kind", f"{r.name}: what is there", "box" if b and b.get("culvert") else "bridge" if b or r.gap >= 20 or (r.real and stream >= 20) else "box",
                                               nbi if b else guess, kind="choice", choices=KINDS, **(known if b else assumed))
    feet = lambda key, label, x, why, low, high, src, **kw: s.add(f"{k}_{key}", f"{r.name}: {label}", float(round(x, 1)), why, units="ft", low=low, high=high, **src, **kw)  # noqa: E731
    road_ft = (b or {}).get("road_width_ft") or {"railroad": 20.0, "road": 32.0}.get(r.kind, 16.0)
    has = b is not None and bool(b.get("length_ft"))
    if kind in CULVERTS:
        c = CULVERTS[kind]
        count = s.add(f"{k}_count", f"{r.name}: number of barrels", spans if b and b.get("culvert") else 1, nbi if b and b.get("culvert") else guess, low=1, high=25, **(known if b and b.get("culvert") else assumed))
        per = (b.get("span_ft") or b["length_ft"] / spans) if has and b.get("culvert") else min(stream, 18.0)
        tall = float(np.clip(min(deep - 2.0, 0.8 * per if kind != "box" else per), 1.5, 12.0))
        if c["shape"] == 1:
            wide = feet("width_ft", "diameter of each pipe", min(per, max(deep - 2.0, 1.5), 8.0), guess, 0.5, 40, assumed)
            tall = wide
        else:
            wide = feet("width_ft", "width of each barrel", per, nbi if has and b.get("culvert") else "As wide as the stream there, under the 20 ft from which bridges are on record.", 0.5, 200,
                        known if has and b.get("culvert") else assumed)
            tall = feet("height_ft", "height of each barrel", tall, guess + " No public record has it.", 0.5, 100, assumed)
        feet("bottom_ft", "bottom of the culvert at its upstream end (project elevation)", r.bed + 0.2, "The streambed in the lidar.", -1000, 30000, assumed)
        feet("length_ft", "length of the culvert along the stream", road_ft + 4.0 * max(deep - tall, 0.0), "The road and its slopes, 2 to 1.", 1, 5000, assumed)
        s.add(f"{k}_n", f"{r.name}: Manning's n inside", c["n"], f"Usual for a {c['label'].lower()}.", low=0.005, high=0.2, advanced=True)
        s.add(f"{k}_loss", f"{r.name}: entrance loss", c["ke"], "HEC-RAS Hydraulic Reference Manual, tables 6-3 to 6-5, for an entrance with a headwall.", low=0.0, high=1.5, advanced=True)
        _clogged(s, k, r, run, float(max(wide, tall)), count)
    elif kind == "bridge":
        total = b["length_ft"] if has else r.gap or 1.2 * stream
        feet("width_ft", "clear width between the abutments, piers included", total, nbi if has else "As wide as the lidar shows it." if r.gap else "A little wider than the stream there.", 1, 10000,
             known if has else assumed)
        deck = 3.0 + (b or {}).get("span_ft", 0.0) / 25.0 if b and b.get("span_ft") else 4.0
        feet("height_ft", "clear height from the streambed to the bottom of the deck", max(deep - deck, 0.4 * deep), "The road's height over the streambed, less a deck as thick as the span needs. No public record "
             "has it.", 0.5, 500, assumed)
        s.add(f"{k}_piers", f"{r.name}: number of piers in the opening", spans - 1, nbi if b else guess, low=0, high=100, **(known if b else assumed))
        if s.get(f"{k}_piers"):
            feet("pier_ft", "width of each pier", 3.0, guess, 0.1, 50, assumed)
        feet("length_ft", "width of the road", road_ft, nbi if (b or {}).get("road_width_ft") else guess, 1, 1000, known if (b or {}).get("road_width_ft") else assumed)
        _clogged(s, k, r, run, 1e9, 1)
    elif kind == "weir":
        feet("width_ft", "length of the low spot along the road", 1.5 * stream, guess, 1, 10000, assumed)
        feet("bottom_ft", "level of the low spot (project elevation)", r.over - 0.3 * deep, guess, -1000, 30000, assumed)
    elif kind == "gate":
        s.add(f"{k}_count", f"{r.name}: number of gates", 1, guess, low=1, high=25, **assumed)
        feet("width_ft", "width of each gate", min(stream, 10.0), guess, 0.5, 200, assumed)
        tall = feet("height_ft", "height of each gate", max(0.4 * deep, 1.0), guess, 0.5, 100, assumed)
        feet("bottom_ft", "sill of the gates (project elevation)", r.bed + 0.2, "The streambed in the lidar.", -1000, 30000, assumed)
        feet("gate_ft", "how far the gates stand open", tall, "Wide open during the whole flood. OpenEAP does not move them.", 0, 100, assumed)
    else:
        s.add(f"{k}_curve", f"{r.name}: water level above the road and flow through it", "", "Your own rating curve as level:flow pairs, project elevation in ft and cfs, for example 342:0, 344:150, 348:900. "
              "It is what passes under or through the road; what runs over the top is added by HEC-RAS.", kind="text", ask=True, check=lambda t: curve_of(t, r.name), **assumed)


def _open_width(r: Road, stream: float) -> float:
    b = r.record
    if b and b.get("length_ft"):
        return float(round(b["length_ft"]))
    return float(round(r.gap or float(np.clip(stream, 20.0, 200.0))))


def _clogged(s: Sheet, k: str, r: Road, run, size_ft: float, count: int) -> None:
    """How much of the opening debris takes. Maryland says how much for a culvert by its size and place."""
    share, why = 0.0, "0 is a clear opening. Debris takes part of the width, as HEC's manual advises for a blocked culvert, not of the height."
    if (run.project.dam.state or "").upper() == "MD" and size_ft < 1e8:
        small, near = size_ft <= 3.0, r.s < 1000.0
        share = 100.0 if small and near else 50.0 if small or near else 0.0
        why = f"Maryland's breach guidance for a culvert of {'up to' if small else 'over'} 36 inches {'less' if near else 'more'} than 1,000 ft below the dam. " + why
    s.add(f"{k}_clogged_pct", f"{r.name}: closed by debris", share, why, units="%", low=0, high=100, source="assumed")


# ------------------------------------------------------------------ what the answers mean for the model


@dataclass
class Way:
    """What stands at one road while the model runs. Levels are on the project's elevations."""
    road: Road
    how: str  # wall | open | structure
    width: float = 0.0  # of an open one, ft
    stream: float = 0.0  # how wide the stream is there by its drainage area, 20 to 200 ft
    parts: dict = field(default_factory=dict)  # of a structure, by the short names of its variables; what debris closes is taken off
    said: str = ""  # what stands there, in words
    by: str = ""  # who says how large it is
    guesses: list[str] = field(default_factory=list)  # what about it is OpenEAP's guess
    keep: bool = True  # an open one stays as the lidar shows it
    top: Optional[float] = None  # the lowest place of the road in the model, once it is built
    dam: Optional[object] = None  # another dam that fails too: other_dams.Fails
    stands: Optional[float] = None  # where the study's own crossing is, feet below the dam, if the map has the road above or below it

    @property
    def s(self) -> float:
        """Where it stands in the model, feet below the dam."""
        return self.road.s if self.stands is None else self.stands

    @property
    def over(self) -> float:
        """The level at which water first runs over the road."""
        return self.road.over if self.top is None else self.top


def cases(v: dict, rows: list[Road]) -> list[str]:
    """The models that the answers ask for: one, or a blocked and an open one whose results are joined."""
    two = v.get("roads") == "both" or (v.get("roads") == "each" and any(v.get(f"road_{r.key}") == "both" for r in rows))
    return ["blocked", "open"] if two else [""]


def decide(s: Sheet, run, reach, rows: list[Road], case: str = "") -> list[Way]:
    """What stands at each road, from the answers. case: which of two models this is, where the answer is to run both."""
    from . import other_dams

    v, out = s.values(), []
    for r in rows:
        if r.kind == other_dams.KIND:
            out.append(other_dams.way(s, run, reach, r))
            continue
        k, way = f"road_{r.key}", str(v.get("roads", "blocked"))
        one = str(v.get(k, "blocked")) if way == "each" else ("open" if r.real else "blocked") if way == "bridges" else way
        one = (case or "blocked") if one == "both" else one
        if one == "structure" or (one == "open" and v.get(f"{k}_kind", "opening") != "opening"):
            out.append(_built(s, k, r))
        elif one == "open":
            own, stream = float(v.get("opening_ft") or 0.0), stream_ft(run, reach, r)
            w = own if way != "each" and own else float(v.get(f"{k}_width_ft") or _open_width(r, stream))
            typed = bool(own) if way != "each" else f"{k}_width_ft" in s._own
            b = r.record
            by = "you" if typed else "National Bridge Inventory" if b and b.get("length_ft") else "the lidar" if r.gap else "the width of the stream"
            shown = bool(r.gap) and not typed and abs(w - r.gap) <= max(0.25 * r.gap, 15.0)
            out.append(Way(r, "open", w, said=f"open, {r.gap if shown else w:,.0f} ft wide", by="the lidar" if shown else by, guesses=[] if typed or shown or by == "National Bridge Inventory" else ["width"], keep=shown))
        else:
            out.append(Way(r, "wall", said="blocked: water gets past only by running over it", by="you"))
        out[-1].stream = float(np.clip(stream_ft(run, reach, r), 20.0, 200.0))
    return out


def answered(sheet: Sheet) -> list[Way]:
    """What stands at each road as the answers are now, with the open one of the two models where both are run. Empty while the banks are not measured."""
    from .ras_scene import NO_FETCH, Reach

    reach = Reach.of(sheet.run)
    rows = measured(sheet.run, reach, sheet.values(), NO_FETCH) or []
    return decide(sheet, sheet.run, reach, rows, "open" if len(cases(sheet.values(), rows)) == 2 else "")


def others(reach, ways: list[Way], v: dict, case: str, to) -> list[tuple[float, float]]:
    """The crossings that stand on no bank worth a question and still have to be open, because the lidar can show the deck of a bridge as solid ground."""
    from .ras_scene import openings

    mode = str(v.get("roads", "blocked"))
    mode = {"blocked": "closed", "each": "bridges"}.get(case or mode if mode == "both" else mode, case or mode)
    rows = [c for c, _ in openings(reach, mode) if reach.within([c], float(v["length_mi"]))]
    at = [to.transform(c["longitude"], c["latitude"]) for c in rows]
    return [p for p in at if all(math.hypot(p[0] - w.road.at[0], p[1] - w.road.at[1]) > 2 * APART_FT for w in ways)]


def _built(s: Sheet, k: str, r: Road) -> Way:
    """A structure as entered: what of it is open, who says so, and which of its sizes are guesses."""
    p: dict = {}
    guesses, known = [], []
    for x in s.vars:
        if x.key.startswith(k + "_"):
            name = x.key[len(k) + 1:]
            p[name] = x.value
            if x.key in s._own:
                known.append("you")
            elif x.source == "assumed":
                if name != "clogged_pct":  # no debris is what the engineer sees, not a size
                    guesses.append(x.label.split(": ", 1)[-1])
            elif x.source:
                known.append(x.source)
    kind, share = p["kind"], float(p.get("clogged_pct") or 0.0) / 100
    by = " and ".join(dict.fromkeys(known)) or "assumed"
    if share >= 0.99:
        return Way(r, "wall", said=f"{KINDS[kind].lower()}, closed by debris: water gets past only by running over the road", by=by, guesses=[])
    if kind == "curve":
        p["curve"] = curve_of(str(p.get("curve") or ""), r.name)
    n = int(p.get("count") or 1)
    closed = f", {share:.0%} of it closed by debris" if share > 0.005 else ""
    size = lambda x: f"{x:,.0f}" if x >= 20 else f"{x:.1f}".removesuffix(".0")  # noqa: E731
    if kind in CULVERTS:
        round_ = CULVERTS[kind]["shape"] == 1
        said = (f"{n} x " if n > 1 else "") + (f"{CULVERTS[kind]['label'].lower()}, {size(p['width_ft'])} ft across" if round_ else
                                                f"{CULVERTS[kind]['label'].lower()}, {size(p['width_ft'])} ft wide and {size(p['height_ft'])} ft high") + closed
        p["width_ft"] *= math.sqrt(1.0 - share) if round_ else 1.0 - share
        p["height_ft"] = p["width_ft"] if round_ else p["height_ft"]
    elif kind == "bridge":
        m = int(p.get("piers") or 0)
        said = f"bridge, {size(p['width_ft'])} ft between the abutments" + (f", {m} pier{'s' if m > 1 else ''}" if m else "") + f", {size(p['height_ft'])} ft high" + closed
        p["width_ft"] *= 1.0 - share
    elif kind == "weir":
        said = f"low spot in the road, {size(p['width_ft'])} ft long, at {p['bottom_ft']:,.1f} ft"
    elif kind == "gate":
        said = f"{n} gate{'s' if n > 1 else ''}, {size(p['width_ft'])} ft wide, open {size(min(p['gate_ft'], p['height_ft']))} ft"
    else:
        said = f"your own rating curve, up to {p['curve'][-1][1]:,.0f} cfs at {p['curve'][-1][0]:,.1f} ft"
    return Way(r, "structure", parts=p, said=said, by=by, guesses=guesses)


def curve_of(text: str, name: str) -> list[tuple[float, float]]:
    """Level and flow pairs from "342:0, 344:150". Raises ValueError with what is wrong."""
    got = []
    for piece in re.split(r"[;,\n]\s*(?=-?[\d.]+\s*:)", text.strip()):
        m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*:\s*(\d[\d,]*(?:\.\d+)?)\s*,?\s*", piece)
        if not m:
            raise ValueError(f"{name}: '{piece.strip()[:40]}' in the rating curve is not a pair of level and flow, such as 344:150")
        got.append((float(m.group(1)), float(m.group(2).replace(",", ""))))
    if len(got) < 2 or any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(got[:-1], got[1:])):
        raise ValueError(f"{name}: the rating curve needs two or more pairs, with the level rising from one to the next and the flow never falling")
    return got


def summary(ways: list[Way], run=None) -> list[str]:
    """One sentence for each kind of answer, for the notes of the run."""
    from .ras_scene import Reach

    out = [without_bank(run)] if run is not None and without_bank(run) else []
    if run is not None and not Reach.of(run).roads_known:
        out.append("The roads below the dam were not known, because their look-up failed. So the model has only the banks that the lidar shows across the valley, and leaves every opening in them as it is.")
    walls = [w for w in ways if w.how == "wall"]
    if walls:
        names = ", ".join(f"{w.road.name} (mile {w.road.mile:g})" for w in walls[:8]) + (f" and {len(walls) - 8} more" if len(walls) > 8 else "")
        out.append(f"{len(walls)} road bank{'s are' if len(walls) > 1 else ' is'} blocked, so that water gets past only by running over the road: {names}.")
    for w in ways:
        if w.how != "wall":
            out.append(f"{w.road.name} (mile {w.road.mile:g}): {w.said}." + (f" Size from {w.by}." if w.by else "") + (f" Guessed: {', '.join(w.guesses)}." if w.guesses else ""))
    return out


__all__ = ["ALL", "KINDS", "ONE", "Road", "Way", "about", "add", "answered", "cases", "curve_of", "decide", "measured", "one_by_one", "summary", "survey", "waiting", "without_bank"]
