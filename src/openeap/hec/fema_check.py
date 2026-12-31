"""OpenEAP's river model against FEMA's: the same geometry that the breach runs take, with FEMA's own 100-year flow in it and open roads, held against the levels of FEMA's study at every one of its cross
sections. Only a model that comes within half a foot at 80% of them may be called validated (gate_limits.yaml), and the largest difference is always named with it.

A study (Study) is what FEMA publishes: the lines of its cross sections with the level of the 1% flood (National Flood Hazard Layer), and the flow at each of them, which stands in the report (Flood Insurance
Study): the table "Floodway Data" gives the area of the floodway and the mean velocity in it, and the two multiplied are the flow; "Summary of Discharges" gives it at a few places."""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import requests
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from . import held, hidden_bed, level, ras1d, ras1d_files, ras1d_run, ras_files, ras_model, ras_read, ras_run, ras_scene, road_tables, their_model
from . import ras_settings as RS
from .hms_model import HecError
from .ras_files import Inflow, OneD, Plan
from .ras_scene import FT_PER_MI, Reach, folder, projection

SID = "q100_no_breach"
TITLE = "FEMA 100-year flood, dam intact"
FLOW_LINE = "Flow"  # 2D: the lines inside the area through which the study's flow comes in, "Flow 1" at the dam
FIRST_HR, MOST_HR, STILL_FT = 8.0, 72.0, 0.02  # 2D has no steady flow: the flow is held until the water moves by no more than that in an hour
FILL, SETTLES_HR = 3.0, 6.0  # the fine mesh starts dry: so many times the flow fills the valley first, and then the study's flow gets so many hours to settle
PASSES, SPOTS_FT = 0.97, 0.1  # or until so much of the flow leaves the valley again, while no more than a few cells still move by more than this
HELD_BY_THE_END_FT = 0.1  # a section whose level moves by more when the level at the model's lower end is another says little about the model
WITHIN_FT = 0.5  # what counts as the same level: FEMA asks the same of a model at high water marks
ONE_SPOT_FT = 200.0  # places of the summary of discharges that lie closer together than this are one point on the map
CLEAR_CELLS = 2.5
PAST_FT = 2000.0
STANDS_OUT = 3.0  # a flow this many times the flows on both sides of it, or that much smaller, is a mistake in the table. Smaller jumps are real where a creek has a side channel or takes in a stream
SLIP_FT = 1000.0  # an odd length in FEMA's file so near the largest change of a level is the likely reason for it
NEAR_FT = 300.0  # a section of the study belongs to our river where its line passes the stream this close
ROUNDED = 0.05  # ft/s, half the last digit of a velocity in the table
FEWEST = 5  # a match at a few sections says little about a river
POLITICAL, MOST_COUNTIES = 22, 4  # the layer of FEMA's map service with the counties and towns; a search takes minutes in each of them
APART_FT = 20.0  # by more than this no flood model misses all along a river. The farthest of OpenEAP's own from lidar, on a large river in Wisconsin, was about 8 ft off in the middle
SHOWN_FT = (1.0, 2.0)  # besides the limit itself: how many sections come so close
HELD = "held against FEMA"  # in run.cache: the scene (ras1d.Scene1D) of the last comparison in the solver of the dam failure, with the tables of its bridges as they came out right
CHECKED = "fema_checked.json"
NOT_THE_RIVER = ("Dam and reservoir", "Breach", "Flows in and out", "Computation", "Runs and output")  # groups of the HEC-RAS list that do not change FEMA's flood in the model
SAME_FLOW = 0.01  # so much wider the bounds of a flow, for the area in the table is of the flood with the floodway's walls


@dataclass
class StudySection:
    """One cross section of FEMA's study."""
    xs: str
    level: float  # of the 1% flood, ft NAVD88
    flow: Optional[float] = None  # cfs, where the report gives it
    area: Optional[float] = None  # of the floodway, sq ft
    velocity: Optional[float] = None  # the mean one in it, ft/s, printed with one decimal
    line: list = field(default_factory=list)  # [lon, lat]
    station: Optional[float] = None  # the study's own distance, ft
    bed: Optional[float] = None  # ft NAVD88
    stream: str = ""
    approximate: bool = False  # FEMA's study of this stream is an approximate one (zone A): none of its sections is on the flood map

    @property
    def flow_from_to(self) -> Optional[tuple[float, float]]:
        """Between what the flow at this section lies. The floodway carries all of it, so it is the area times the velocity, and that is rounded."""
        if self.flow:
            return self.flow * 0.995, self.flow * 1.005
        if self.area and self.velocity:
            return self.area * (self.velocity - ROUNDED), self.area * (self.velocity + ROUNDED)
        return None


@dataclass
class Study:
    stream: str
    source: str
    sections: list[StudySection]
    datum: str = "NAVD88"
    roughness: list[dict] = field(default_factory=list)  # Manning's n that FEMA names for these streams
    nodes: list[dict] = field(default_factory=list)  # its summary of discharges, 1% flood

    @classmethod
    def load(cls, f: Path) -> "Study":
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        return cls(**{**d, "sections": [StudySection(**x) for x in d["sections"]]})

    def save(self, f: Path) -> None:
        Path(f).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")


@dataclass
class Placed:
    """A section of the study on our river."""
    x: StudySection
    s: float  # ft down the river from the dam


def place(study: Study, river: np.ndarray, epsg: int) -> list[Placed]:
    """Where the sections cross our river, from the dam down."""
    to, line, out = projection(epsg), LineString(river), []
    for x in study.sections:
        if len(x.line) < 2:
            continue
        p = LineString([to.transform(*q[:2]) for q in x.line])
        both = p.intersection(line)
        if not both.is_empty:
            spots = [g.centroid for g in getattr(both, "geoms", [both])]
            at = float(np.mean([line.project(g) for g in spots]))
        elif p.distance(line) <= NEAR_FT:
            at = line.project(Point(*min(((q.x, q.y) for q in (p.interpolate(k, normalized=True) for k in np.linspace(0, 1, 41))), key=lambda q: line.distance(Point(*q)))))
        else:
            continue
        if 0.0 < at < line.length:
            out.append(Placed(x, at))
    return sorted(out, key=lambda q: q.s)


def on_channel(rows: list[Placed], b, to) -> list[Placed]:
    """The sections where they cross the stream in the lidar, as distances of our own cross sections. The line on the map can lie hundreds of feet beside the stream, and on a steep creek that is feet of water."""
    sc = b.scene
    line = LineString(b.cover.line if b.cover is not None else sc.river_line)
    s, c = (np.array(x, float) for x in zip(*((x.s, line.project(Point(*q))) for x, q in zip(sc.valley, sc.river_line[-len(sc.valley):]))))
    up = np.r_[True, np.diff(np.maximum.accumulate(c)) > 0]
    s, c, out = s[up], c[up], []
    for r in rows:
        both = LineString([to.transform(*q[:2]) for q in r.x.line]).intersection(line)
        if both.is_empty:
            out.append(r)
            continue
        spots = [line.project(g.centroid) for g in getattr(both, "geoms", [both])]
        at = min(spots, key=lambda k: abs(float(np.interp(k, c, s)) - r.s))  # a winding stream crosses it more than once
        out.append(Placed(r.x, float(np.interp(at, c, s))) if c[0] <= at < c[-1] else Placed(r.x, max(r.s, float(s[-1]) + 1.0)) if at >= c[-1] else r)
    return sorted(out, key=lambda q: q.s)


def from_the_dam(run) -> list[tuple[float, float]]:
    """The stream on the map from the dam down, (lon, lat). Its line on file begins where the map's piece of stream does, at 34 of 73 dams with a FEMA model more than a quarter of a mile above the dam, at one 4.5 miles.
    The miles of the search for FEMA's model count from the dam (413)."""
    from ..research import sources
    return sources.line_below(Reach.of(run).line, run.project.dam.longitude, run.project.dam.latitude)


def whole_river(run, river: np.ndarray, epsg: int) -> np.ndarray:
    """The model's river with the stream on the map below its end: the study goes on there."""
    line = np.column_stack(projection(epsg).transform(*np.array([p[:2] for p in Reach.of(run).line], float).T))
    on = LineString(line)
    end, far = on.project(Point(river[-1])), np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return np.vstack([river, line[far > end + 1.0]])


def _without_misprints(runs: list[list]) -> list[list]:
    """A river doesn't grow to three times its flow, or shrink to a third, and go back at the next section. Where the study says so its table has a mistake. In South Carolina one section had 70,251 cfs
    between two with 6,006 and 7,106, and that held our water up to 8 ft too high for two miles above it. The section that stands out most goes first."""
    q = [math.log((lo + hi) / 2) for *_, lo, hi in runs]
    while len(q) > 2:
        out = [min(b - a, b - c) if b > a else min(a - b, c - b) for a, b, c in zip(q, q[1:], q[2:])]
        i = int(np.argmax(out))
        if out[i] <= math.log(STANDS_OUT):
            break
        q, runs = q[:i + 1] + q[i + 2:], runs[:i + 1] + runs[i + 2:]
    return runs


def flows(rows: list[Placed]) -> list[tuple[float, float]]:
    """(from where on, cfs) down the river. Sections in a row whose bounds have a flow in common have that one. Between two flows the change is put half way: the report does not say where its model made it."""
    runs: list[list] = []  # [first s, last s, least, most]
    for r in rows:
        if (f := r.x.flow_from_to) is None:
            continue
        lo, hi = f[0] * (1 - SAME_FLOW), f[1] * (1 + SAME_FLOW)
        if runs and max(lo, runs[-1][2]) <= min(hi, runs[-1][3]):
            runs[-1][1:] = [r.s, max(lo, runs[-1][2]), min(hi, runs[-1][3])]
        else:
            runs.append([r.s, r.s, lo, hi])
    runs = _without_misprints(runs)
    return [(0.0 if i == 0 else (runs[i - 1][1] + a) / 2, (lo + hi) / 2) for i, (a, _, lo, hi) in enumerate(runs)]


def with_nodes(study: Study, rows: list[Placed], river: np.ndarray, epsg: int, area_at: Callable[[float], float]) -> list[Placed]:
    """Where the report prints no flow at a stream's sections, they get that of the nearest place in its summary of discharges, and those of a stream without any flow leave the comparison: another stream's flow
    says nothing about their levels. Some databases put all places of a stream on one point. Then the drainage area tells which is which. area_at: OpenEAP's, in square miles, at a river mile."""
    to, line, out = projection(epsg), LineString(river), []
    for name in {r.x.stream for r in rows}:
        mine = [r for r in rows if r.x.stream == name]
        if all(r.x.flow_from_to is None for r in mine):
            there = [(line.project(Point(*to.transform(*n["at"][:2]))), float(n["cfs"]), float(n.get("sqmi") or 0.0)) for n in study.nodes if n.get("stream") == name and n.get("at") and n.get("cfs")]
            if not there:
                continue
            if len(there) > 1 and max(t[0] for t in there) - min(t[0] for t in there) < ONE_SPOT_FT and len({t[1] for t in there}) > 1:
                known = sorted((np.log(a), np.log(q)) for _, q, a in there if a > 0)
                if len(known) < 2:
                    continue
                for r in mine:
                    r.x.flow = float(np.exp(np.interp(np.log(max(area_at(r.s / FT_PER_MI), 1e-3)), *zip(*known))))
            else:
                for r in mine:
                    r.x.flow = min(there, key=lambda q: abs(q[0] - r.s))[1]
        out += mine
    return sorted(out, key=lambda r: r.s)


def their_roughness(study: Study, rows: list[Placed], sections: list, place_in_range: float) -> int:
    """Give our cross sections the study's own Manning's n, stream by stream: for the channel a value inside its range (0 its low end, 1 its high end), and beside it the land cover's values, held inside the
    study's range. Returns how many sections got one."""
    def ranges(stream: str) -> list[Optional[tuple[float, float]]]:
        mine = [r for r in study.roughness if re.sub(r"\s*\(.*", "", str(r.get("WTR_NM"))).strip().lower() == re.sub(r"\s*\(.*", "", stream).strip().lower()]
        found = ([float(x) for r in mine for x in re.findall(r"\d*\.\d+", str(r.get(k))) if 0.01 <= float(x) <= 0.3] for k in ("CHANNEL_N", "OVERBANK_N"))
        return [(min(f), max(f)) if f else None for f in found]

    known, n = {s: ranges(s) for s in {r.x.stream for r in rows}}, 0
    for x in sections:
        ch, over = known[min(rows, key=lambda r: abs(r.s - x.s)).x.stream] if rows else (None, None)
        lo, hi = x.banks
        if ch or over:
            n += 1
            x.n = [(a, round(ch[0] + place_in_range * (ch[1] - ch[0]), 4) if ch and lo <= a < hi else round(float(np.clip(q, *over)), 4) if over and not lo <= a < hi else q) for a, q in x.n]
    return n


def their_bed(rows: list[Placed], sections: list) -> int:
    """Lower the channel to the bed that the study names at its sections. The lidar shows the water of the day it was flown and not the ground under it: in the Connecticut River that is 30 ft of depth.
    Returns how many sections were lowered."""
    known = [r for r in rows if r.x.bed is not None]
    if len(known) < 2:
        return 0
    s, bed = np.array([r.s for r in known]), np.array([r.x.bed for r in known], float)
    return sum(hidden_bed.lower(x, float(np.interp(x.s, s, bed))) for x in sections if x.theirs is None and s[0] - NEAR_FT <= x.s <= s[-1] + NEAR_FT)


def level_at(rows: list[Placed], s: float) -> Optional[float]:
    """The study's level at the lower end of our model, where that lies inside the study: a bridge further down can hold the water up there. A little past its last section its slope goes on.
    None: further beyond."""
    if len(rows) < 2 or not rows[0].s <= s <= rows[-1].s + PAST_FT:
        return None
    at, level = [r.s for r in rows], [r.x.level for r in rows]
    if s <= at[-1]:
        return round(float(np.interp(s, at, level)), 2)
    k = next((i for i in range(len(rows) - 2, -1, -1) if at[-1] - at[i] >= PAST_FT), 0)
    slope = max(level[k] - level[-1], 0.0) / max(at[-1] - at[k], 1.0)
    return round(level[-1] - slope * (s - at[-1]), 2)


def flow_at(steps: list[tuple[float, float]], s: float) -> float:
    return next(q for a, q in reversed(steps) if a <= s or a == steps[0][0])


@contextmanager
def as_in_the_study(run, **ras):
    """The run with open roads, no breach cut into the ground or cells laid out for one and no roughness for one, as in FEMA's model, whatever the project says. Nothing of the project changes."""
    keep, cache, m = run.project.models.ras, dict(run.cache), run.project.models
    m.ras = {**{k: v for k, v in keep.items() if not k.startswith("road_")}, "roads": "open", "breach_floor": False, "breach_cells": 0.0, "near_dam_n": 1.0, **ras}
    try:
        yield
    finally:
        m.ras = keep
        run.cache.clear()
        run.cache.update(cache)


def write_steady(sc, steps: list[tuple[float, float]], pl: Plan, prj: Path, version: str) -> None:
    """A steady plan, as FEMA computes its profiles: at every section the study's flow there, and at the lower end the study's level, or normal depth beyond it.
    A second profile has another level at the end (one foot more, or half the slope): sections that move with it say nothing about our model."""
    name, rows, last = ras_files._name, [], None
    for i, x in enumerate(sc.sections):
        q = flow_at(steps, x.s if i > 1 else 0.0)
        if q != last:
            rows += [f"River Rch & RM={name(ras1d.RIVER)},{name(ras1d.REACH)},{name(x.rs, 8)}", 2 * ras_files.fit(round(q, 1))]
            last = q
    level, slope = sc.outlet_level, sc.outlet_slope
    ends = [["Dn Type= 1 ", f"Dn Known WS={level + i:g}"] if level is not None else ["Dn Type= 3 ", f"Dn Slope={slope / (1 + i):g}"] for i in (0, 1)]
    ras_files.put(prj.with_suffix(".f01"), "\n".join([f"Flow Title={TITLE}", f"Program Version={version}", "Number of Profiles= 2 ", "Profile Names=100 years,Other end", *rows,
                                                      *(y for i, end in enumerate(ends, 1) for y in (f"Boundary for River Rch & Prof#={name(ras1d.RIVER)},{name(ras1d.REACH)}, {i} ", "Up Type= 0 ", *end)),
                                                      *(y for rs, gate, high, many in ras1d_files.their_gates(sc) for y in (f"Gate Openings={name(ras1d.RIVER)},{name(ras1d.REACH)},{name(rs, 8)},{gate:<12},", *ras_files.table([high, many] * 2)))]) + "\n")
    for f, old, new in ((prj, "Unsteady File=u01", "Flow File=f01"), (prj.with_suffix(".p01"), "Flow File=u01", "Flow File=f01"), (prj.with_suffix(".p01"), "Run UNet= 1", "Run UNet= 0")):
        ras_files.put(f, f.read_bytes().decode("cp1252").replace("\r\n", "\n").replace(old, new))


def _over_the_banks(sc, prj: Path) -> None:
    """HEC-RAS computes how much leaves the river at the structures along its banks (split flow), and takes it off the flow below."""
    f, at = prj.with_suffix(".p01"), [rs for x in sc.valley if x.theirs is not None for rs in ras1d_files.structures(x)[len(x.theirs.after):]]
    lines = f.read_bytes().decode("cp1252").replace("\r\n", "\n").split("\n")
    i = next(i for i, x in enumerate(lines) if x.startswith("Computation Interval="))
    lines[i:i] = [f"Optimized Weir={ras_files._name(ras1d.RIVER)},{ras_files._name(ras1d.REACH)},{ras_files._name(rs, 8)}" for rs in at]
    ras_files.put(f, "\n".join(lines))


def plan_1d(v: dict, most: float) -> Plan:
    """What the plan file asks for beside the flows. Nothing in it depends on time."""
    return Plan(SID, TITLE, datetime(2000, 1, 1), 1.0, 0.0, (60, np.full(2, most)), one=OneD((ras1d.RIVER, ras1d.REACH, "0"), friction=int(v.get("friction", 1))), start_flow_cfs=most)


@dataclass
class Steady:
    """What HEC-RAS gives for the sections below the dam (Scene1D.valley), in the shape of a flood that stands still (ras_read.Plan)."""
    t_hr: np.ndarray
    wse: np.ndarray
    face_flow: np.ndarray
    other_end: np.ndarray  # the levels with another level at the lower end

    @property
    def top(self) -> np.ndarray:
        return self.wse[-1]


def read_steady(hdf: Path, sc) -> Steady:
    import h5py

    with h5py.File(hdf, "r") as f:
        g = f["Results/Steady/Output/Output Blocks/Base Output/Steady Profiles/Cross Sections"]
        rs = [ras1d_run._text(x["RS"]) for x in f["Geometry/Cross Sections/Attributes"][()]]
        order = [rs.index(x.rs) for x in sc.valley]
        levels, q = g["Water Surface"][()].astype(float)[:, order], g["Flow"][()].astype(float)[0, order]
    return Steady(np.array([0.0, 1.0]), np.vstack([levels[0]] * 2), np.vstack([q, q]), levels[1])


def length_for(run, study: Study, farthest_mi: float, method: str = "1d", flows_known: bool = False) -> float:
    """How many miles of river to model for the comparison: down to the study's last section, no further than farthest_mi and than OpenEAP's own model of this dam."""
    with as_in_the_study(run, method=method):
        v = RS.ras(run).values()
    epsg, most = int(v["epsg"]), min(farthest_mi, float(v["length_mi"]))
    to = projection(epsg)
    line = np.column_stack(to.transform(*np.array([p[:2] for p in Reach.of(run).line], float).T))
    above = LineString(line).project(Point(*to.transform(*from_the_dam(run)[0]))) / FT_PER_MI  # the line begins above the dam; the model may be longer by that, which only takes time
    rows = place(study, line, epsg)
    at = [r.s / FT_PER_MI for r in (rows if flows_known else with_nodes(study, rows, line, epsg, Reach.of(run).area_at))]
    if not at or at[0] - above > most:
        raise HecError(f"The study has no section with a flow in the first {most:g} miles below the dam.")
    return round(min(most, max(at[-1] - 0.02, 0.5)), 2)


def run_1d(run, study: Study, prog, say: Callable[[str], None] = lambda s: None, http=None, timeout_s: float = 1800.0, name: str = "fema_1d", their_n: Optional[float] = None, farthest_mi: Optional[float] = None,
           theirs: Optional[tuple[list, dict]] = None, bed: Union[bool, str] = False, used: bool = False, stood: Sequence[Sequence] = (), **ras) -> dict:
    """Build the 1D model, send FEMA's flow through it and compare. ras: variables of the HEC-RAS list for a trial.
    their_n: with the study's own roughness, at this place in its range (their_roughness). farthest_mi: end the model where the study ends, at this mile at the latest.
    theirs: FEMA's own model of these streams (their_model.moved) with its flows (their_model.discharges), to take its sections and bridges. bed: with the bed that the study names, see their_bed; "water": with the depth of the usual flow under the lidar's water, see hidden_bed.py.
    used: as the flood of a dam failure has the model. FEMA's sections with the lengths beside the channel and the roughness that OpenEAP gives them for it (their_model.splice), and the levels from the solver that it runs on (held.py).
    Else, and for "steady_ft" then too, FEMA's sections as they are, in steady flow, as in FEMA's study: that shows whether these files are the ones behind the published levels.
    stood: what an earlier comparison has found that steady flow to do in FEMA's model, see their_model.stood."""
    out = folder(run) / name
    if farthest_mi is not None and "length_mi" not in ras:
        ras["length_mi"] = length_for(run, study, farthest_mi, flows_known=theirs is not None)
    with as_in_the_study(run, method="1d", **ras):
        sheet = RS.ras(run)
        if sheet.open:
            raise HecError(sheet.unanswered())
        v, water, given, lowered = sheet.values(), None, 0, 0

        def model(used: bool):
            """(the model with the study's sections in it, those of the study's sections on the map that stand on its river)"""
            b = ras1d.build(run, sheet, http, say, water, 1.0, "")
            if theirs is not None:
                mapped = place(study, whole_river(run, b.river, b.epsg), b.epsg)
                their_model.splice(b, theirs[0], projection(b.epsg), lambda x: level_at(mapped, x), water, used=used, flows=theirs[1], fit=their_model.fits(run), published=[q.s for q in mapped], stood=stood)
            rows = on_channel(place(study, whole_river(run, b.river, b.epsg), b.epsg), b, projection(b.epsg))
            if theirs is not None:
                rows = their_model.on_their_sections(rows, b.scene.valley, projection(b.epsg))
            b.scene.outlet_level = level_at(rows, float(b.scene.valley[-1].s))
            return b, rows

        for look in (True, False):  # the sections reach as high as the first run's water in the second one
            b, rows = model(False)
            if theirs is None:
                rows = with_nodes(study, rows, whole_river(run, b.river, b.epsg), b.epsg, Reach.of(run).area_at)
            steps = flows(rows) if theirs is None else [(x.s, theirs[1][id(x.theirs.body)]) for x in b.scene.valley if x.theirs is not None and id(x.theirs.body) in theirs[1]] or flows(rows)
            if not steps:
                raise HecError("The study gives no flow at a section on this river.")
            if bed == "water":
                lowered = hidden_bed.under_water(b.scene.valley, hidden_bed.usual_flow(run), float(v["channel_n"]))
            elif bed:
                lowered = their_bed(rows, b.scene.valley)
            else:
                lowered = hidden_bed.into(run, b, v)
            if their_n is not None:
                given = their_roughness(study, rows, b.scene.sections, their_n)
            pl = plan_1d(v, max(q for _, q in steps))
            road_tables.size(b.scene, [pl])
            version = ras_run.version_text(prog)
            prj = ras_files.write(b.scene, [pl], out, version)
            write_steady(b.scene, steps, pl, prj, version)
            _over_the_banks(b.scene, prj)
            say("Running HEC-RAS with FEMA's 100-year flow")
            r = read_steady(ras_run.compute(prog, prj, 1, timeout_s, say), b.scene)
            water = ras1d.Water.of(b, r, water)
        if theirs is not None:
            here = [[x.theirs.rs, round(float(x.s), 1), round(float(w), 3), round(float(q), 1)] for x, w, q in zip(b.scene.valley, r.top, r.face_flow[-1]) if x.theirs is not None]
            stood = stood if their_model.covered(here, stood) else here
        mine = model(True)[0] if used and theirs is not None else b
    s, top, still = np.array([x.s for x in b.scene.valley]), r.top, None
    if used and (still := held.hold(mine, v, sheet, prog, out / "held", steps, r.top, water, timeout_s, say, lambda x: float(np.interp(x, s, r.face_flow[-1])))) is not None:
        level, there, swings = still.at(s)
        top = np.where(there, level, r.top)
    table = compare(rows, steps, lambda x: float(np.interp(x, s, top)), float(s[-1]))
    for x in table:
        x["moves_with_the_end_ft"] = round(float(np.interp(x["river_mile"] * FT_PER_MI, s, r.other_end - r.top)), 2)
        if still is not None:
            x["steady_ft"] = round(float(np.interp(x["river_mile"] * FT_PER_MI, s, r.top)), 2)
            if (up := float(np.interp(x["river_mile"] * FT_PER_MI, s, np.where(there, swings, 0.0)))) > held.SWINGS_FT:  # of a level that never stands still the one farthest from FEMA's counts
                far = x["model_ft"] + math.copysign(up / 2, x["diff_ft"])
                x.update(model_ft=round(far, 2), diff_ft=round(far - x["fema_ft"], 2), swings_ft=round(up, 2))
        x["counts"] = abs(x["moves_with_the_end_ft"]) < HELD_BY_THE_END_FT and (still is None or float(np.interp(x["river_mile"] * FT_PER_MI, s, there)) > 0.99)
        if theirs is not None and x["river_mile"] * FT_PER_MI < steps[0][0] - 5.0:  # above FEMA's first section stand our own, and FEMA's flow there is not known: it can be another stream's
            x["counts"], x["above_their_model"] = False, True
        if theirs is not None and (q := min((y for y in b.scene.valley if y.theirs is not None), key=lambda y: abs(y.s - x["river_mile"] * FT_PER_MI)).theirs.named_cfs) is not None:
            x["named_cfs"] = round(q)
    res = {"method": "1d", "roughness": {k: x for k, x in v.items() if k == "channel_n" or re.fullmatch(r"n_\d+", k)}, "sections": len(s), "sections_with_their_n": given, "sections_with_their_bed": lowered, "on_their_sections": theirs is not None, **({"stood": stood} if theirs is not None else {}), "end_level_ft": b.scene.outlet_level, "solver": "unsteady" if still is not None else "steady", "steps_cfs": [[round(a), round(c)] for a, c in steps], "table": table, "notes": b.notes,
           "flow_along": [[round(float(a)), round(float(q))] for a, q in zip(s, r.face_flow[-1])],  # what stays in the river, where some of it leaves over the banks
           "profile": [[round(float(a)), round(float(c.z[(c.sta >= c.banks[0]) & (c.sta <= c.banks[1])].min()), 2), round(float(w), 2)] for a, c, w in zip(s, b.scene.valley, top)]}
    (out / "fema_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if still is not None:
        run.cache[HELD] = mine.scene
        res["above_the_roads"] = held.above_the_roads(mine.scene, still)
    return {**res, "built": b, "result": r}


def compare(rows: list[Placed], steps: list[tuple[float, float]], at: Callable[[float], float], until: float) -> list[dict]:
    """Our level at every section of the study that the model reaches."""
    out = []
    for r in rows:
        if r.s > until:
            break
        ours = at(r.s)
        out.append({"xs": r.x.xs, "river_mile": round(r.s / FT_PER_MI, 3), "fema_ft": r.x.level, "model_ft": round(ours, 2), "diff_ft": round(ours - r.x.level, 2), "fema_cfs": round(flow_at(steps, r.s)),
                    "fema_bed_ft": r.x.bed, "approximate": r.x.approximate})
    return out


def lines_in(b, steps: list[tuple[float, float]], first_ft: float, cell: float) -> tuple[list[Inflow], dict[str, tuple[int, np.ndarray]]]:
    """Lines across the stream inside the 2D area, each bringing what the study's flow grows by there. Where it gets smaller the line takes water out."""
    river, out, flows_, had, last = LineString(b.river), [], {}, 0.0, -np.inf
    shut = shapely.union_all([LineString(b.scene.dam_line), *(LineString(k.line) for k in b.scene.links)])  # the dam and the roads: a bridge in 2D may not share a cell with a line that brings water
    end = river.length - 3.0 * cell

    def line_at(at: float) -> np.ndarray:
        p, d = (np.array(river.interpolate(at + k).coords[0]) for k in (0.0, 0.5 * cell))
        u = (d - p) / max(float(np.hypot(*(d - p))), 1e-6)
        return np.array([p + k * cell * np.array([-u[1], u[0]]) for k in (0.75, 0.0, -0.75)])

    for s, q in steps:
        at = max(s, first_ft)
        while at <= end and shut.distance(LineString(line_at(at))) < CLEAR_CELLS * cell:  # HEC-RAS refuses two boundaries in one cell
            at += 0.5 * cell
        if at > end:
            break
        if at - last < 3.0 * cell:  # one line for both
            flows_[out[-1].name] = (60, flows_[out[-1].name][1] + q - had)
        else:
            out.append(Inflow(f"{FLOW_LINE} {len(out) + 1}", line_at(at)))
            flows_[out[-1].name] = (60, np.full(int(MOST_HR) + 2, q - had))
            last = at
        had = q
    return out, flows_


def filling(r) -> float:
    """What the valley still took up in the last hour of a 2D run, in cfs."""
    hour, n = int(np.searchsorted(r.t_hr, r.t_hr[-1] - 1.0)), len(r.mesh.area)
    rise = np.nan_to_num(np.maximum(r.wse[-1][:n], r.mesh.low[:n]) - np.maximum(r.wse[hour][:n], r.mesh.low[:n]))
    return float((rise * np.nan_to_num(r.mesh.area)).sum() / 3600.0 / max(r.t_hr[-1] - r.t_hr[hour], 0.1))


def filled(r) -> float:
    """About how much water stands in the valley at the end of a 2D run, in cfs times hours: half of what the lowest ground of the cells would give."""
    n = len(r.mesh.area)
    return float(0.5 * (np.nan_to_num(np.maximum(r.wse[-1][:n] - r.mesh.low[:n], 0.0)) * np.nan_to_num(r.mesh.area)).sum() / 3600.0)


def across(line: np.ndarray, r, polygons: list, ground) -> Optional[dict]:
    """The water of a 2D run along a section of the study: its mean level, by the width of the water and by what it carries (depth to the power 5/3), and between what levels it lies."""
    ln, level, wide, deep = LineString(line), [], [], []
    for i, g in polygons:
        if not g.intersects(ln):
            continue
        p = shapely.get_coordinates(shapely.segmentize(g.intersection(ln), 5.0))
        d = r.wse[-1][i] - ground.at(p)
        d = d[np.isfinite(d) & (d > 0.1)]
        if len(d):
            level.append(float(r.wse[-1][i]))
            wide.append(len(d))
            deep.append(float((d ** (5 / 3)).sum()))
    if not level:
        return None
    return {"mean": float(np.average(level, weights=wide)), "carried": float(np.average(level, weights=deep)), "low": min(level), "high": max(level)}


def run_2d(run, study: Study, prog, say: Callable[[str], None] = lambda s: None, http=None, timeout_s: float = 7200.0, name: str = "fema_2d", farthest_mi: Optional[float] = None, own_cell_ft: float = 0.0,
           theirs: Optional[tuple[list, dict]] = None, flow_along: Optional[list] = None, **ras) -> dict:
    """The same in 2D: a first look with large cells, then a mesh as fine as the width of this flood asks for, as OpenEAP makes one for the sunny-day flood. own_cell_ft: the size of its cells, 0: OpenEAP's choice.
    theirs: as in run_1d. In 2D the channel of FEMA's model is cut into the ground, with its roughness there, and its bridges and culverts stand in the roads.
    flow_along: the same of run_1d. FEMA's model loses the water that runs over a levee for good; in 2D it would stand between the levee and the mesh's edge, so it is taken out along the stream as it is there."""
    out = folder(run) / name
    if farthest_mi is not None and "length_mi" not in ras:
        ras["length_mi"] = length_for(run, study, farthest_mi, "2d", theirs is not None)
    if theirs is not None and (n := their_model.channel_n(theirs[0])):
        ras.setdefault("channel_n", n)
    with as_in_the_study(run, method="2d", **ras):
        sheet = RS.ras(run)
        if sheet.open:
            raise HecError(sheet.unanswered())
        v, version = sheet.values(), ras_run.version_text(prog)
        run.cache[their_model.FOLDER] = their_model.TheirModel(*theirs, study) if theirs is not None else None  # without it the project's own one, if it has one, stays out
        b = ras_scene.build(run, sheet, http, say, look=True)
        whole = whole_river(run, b.river, b.epsg)
        rows = place(study, whole, b.epsg)
        level = level_at(rows, LineString(b.river).length)
        if theirs is None:
            rows = with_nodes(study, rows, whole, b.epsg, Reach.of(run).area_at)
        steps = flows(rows) if theirs is None else [(s, theirs[1][id(x.body)]) for s, x, _, _ in their_model.along(theirs[0], b.river) if id(x.body) in theirs[1]]
        if flow_along and min(q for _, q in flow_along) < 0.98 * max(q for _, q in steps):
            steps = [(float(a), float(q)) for a, q in flow_along if a >= steps[0][0] - 1.0]
            steps = [q for i, q in enumerate(steps) if i == 0 or i == len(steps) - 1 or abs(q[1] - steps[i - 1][1]) > 1.0]
        steps = [q for i, q in enumerate(steps) if i == 0 or q[1] != steps[i - 1][1]]
        if not steps:
            raise HecError("The study gives no flow at a section on this river.")
        toe = float(v["toe_ft"])

        def computed(b, step_s: float, seldom: bool, hours: float = FIRST_HR, fill: int = 0):
            sc, cell = b.scene, b.scene.cell_ft
            sc.outlet_level, sc.more_out, sc.inflows = level, [], []
            sc.fills, side = lines_in(b, steps, toe + 2.0 * cell, cell)
            for _, q in side.values():
                q[:fill] *= FILL
            low, dry = sc.elev_volume[0][0], min(z for _, z in sc.dam_profile) - 5.0
            pl = Plan(SID, TITLE, datetime(2000, 1, 1), hours, round(max(low + 0.5, dry), 2), (60, np.zeros(int(MOST_HR) + 2)), side, interval=ras_model._interval(step_s), equation=int(v["equation"]),
                      courant=(float(v["courant_max"]), float(v["courant_min"])) if v["adjust_step"] else None, double_after=int(v.get("double_after", 5)), theta=float(v["theta"]), ws_tol=float(v["ws_tol_ft"]),
                      volume_tol=float(v["volume_tol_ft"]), max_iterations=int(v["max_iterations"]), cores=int(v["cores"]), hydrograph_s=300.0, mapping_interval="10MIN")
            prj = ras_model.files(b, [pl], v, out, version, look=seldom)
            ras_model._terrain(prog, prj, say)
            if not seldom:
                ras_model._land_cover(b, [pl], prj, prog, timeout_s, say)
            while True:
                say(f"HEC-RAS in 2D, FEMA's flow for {pl.hours:g} hours, {len(sc.cells):,} cells of {cell:g} ft")
                r = ras_model._flood(prog, prj, 1, SID, timeout_s, say)
                hour = int(np.searchsorted(r.t_hr, r.t_hr[-1] - 1.0))
                moves = float(np.nanpercentile(np.abs(r.wse[-1] - r.wse[hour]), 99.5))
                if moves <= (0.2 if seldom else STILL_FT) or pl.hours >= MOST_HR or not seldom and moves <= SPOTS_FT and abs(filling(r)) <= (1.0 - PASSES) * max(q for _, q in steps):
                    return r, prj, pl, moves
                pl.hours = min(1.5 * pl.hours, MOST_HR)
                ras_files.write_plan(sc, pl, 1, prj, version, flows=True)

        r, *_ = computed(b, RS.finer_step(float(v["step_s"]), 1.0) if b.scene.cell_ft <= float(v["cell_ft"]) else float(v["step_s"]), True)
        area, under = (ras_read.flood_ground(r, b.scene, b.ground, x) for x in (0.0, ras_model.LOOK_LOW_FT))
        far = max(LineString(b.river).intersection(area.buffer(b.scene.cell_ft)).length, b.scene.cell_ft)
        wide = area.area / far
        cell = own_cell_ft or RS.sunny_cell(v, wide, far, FIRST_HR, under.area / far)
        site, f, water = b.site, b, filled(r)
        b = ras_scene.own_mesh(run, f, under, cell, RS.sunny_room(cell, wide), ras_scene.Highest.of(r, f), say)
        b.cover = ras_scene._cover(site.rc, site.gr, site.way.river, Polygon(b.scene.perimeter), b.epsg, v, http, say, b.notes, cell) if str(v["n_by"]) == "cover" else None
        for x in (".g01.hdf", ".p01.hdf"):
            out.joinpath(ras_files.NAME + x).unlink(missing_ok=True)
        fill = max(round(water / FILL / max(q for _, q in steps)), 1)
        r, prj, pl, moves = computed(b, RS.finer_step(float(v["step_s"]), cell / float(v["cell_ft"])), False, max(fill + SETTLES_HR, FIRST_HR), fill)
    to, polys = projection(b.epsg), cells_of(prj.with_suffix(".p01.hdf"))
    end, table = LineString(b.river).length, []
    tree = shapely.STRtree([g for _, g in polys])
    for x in rows:
        if x.s > end:
            break
        line = np.array([to.transform(*q[:2]) for q in x.x.line])
        w = across(line, r, [polys[i] for i in tree.query(LineString(line))], b.ground)
        if w is not None:
            table.append({"xs": x.x.xs, "river_mile": round(x.s / FT_PER_MI, 3), "fema_ft": x.x.level, "model_ft": round(w["carried"], 2), "diff_ft": round(w["carried"] - x.x.level, 2), "mean_by_width_ft": round(w["mean"], 2),
                          "lowest_ft": round(w["low"], 2), "highest_ft": round(w["high"], 2), "fema_cfs": round(flow_at(steps, x.s)), "fema_bed_ft": x.x.bed, "approximate": x.x.approximate})
    res = {"method": "2d", "roughness": {k: x for k, x in v.items() if k == "channel_n" or re.fullmatch(r"n_\d+", k)}, "cells": len(b.scene.cells), "cell_ft": cell, "wide_ft": round(wide), "hours": pl.hours, "still_moves_ft": round(moves, 3), "still_fills_cfs": round(filling(r)),
           "volume_error_pct": r.volume_error_pct, "out_cfs": round(float(r.outlet_flow[-1])), "end_level_ft": level, "steps_cfs": [[round(a), round(c)] for a, c in steps], "table": table, "notes": b.notes}
    (out / "fema_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return {**res, "built": b, "result": r}


def cells_of(hdf: Path) -> list[tuple[int, object]]:
    """(number, shape) of every cell of the mesh, by the corners HEC-RAS gives it."""
    import h5py

    with h5py.File(hdf, "r") as f:
        g = f[ras_read.GEO]
        p, at = g["FacePoints Coordinate"][()], g["Cells FacePoint Indexes"][()]
    return [(i, Polygon(p[k])) for i, k in enumerate(x[x >= 0] for x in at) if len(k) > 2]


# ------------------------------------------------------------------ the check of a project, for its owner


def river_mark(run, built: int = 0) -> str:
    """What the river in the model is made of: ground, channel, roughness, sections or mesh, roads, and FEMA's own model where the project has it. A check holds for this and no other.
    built: 0 for this OpenEAP's way of building the model, else that of an older one (ras_model.BUILT)."""
    from . import own_ground, survey

    sheet = RS.ras(run)
    v = {x.key: x.value for x in sheet.vars if x.group not in NOT_THE_RIVER}
    return ras_model.fingerprint({"built": built or ras_model.BUILT, "river": v, "ground": own_ground.mark(run, sheet.values()), "theirs": their_model.mark(run), **({"survey": x} if (x := survey.mark(run, sheet.values())) else {}),
                                   **({"one_equation": x} if (x := their_model.alone(run)) else {}), **({"over_the_roads": x} if (x := their_model.over(run)) else {}),
                                   **({"above_the_rims": x} if (x := their_model.calm(run)) else {}), **({"past_the_rims": x} if (x := their_model.past(run)) else {}), **their_model.drowned(run)})


@dataclass(frozen=True)
class County:
    """A county that the river runs through, with FEMA's flood map of it."""
    flood_map: str  # FEMA's id of the map: 21047C of a county, 210067 of a town, here Lexington in Kentucky
    number: str  # the county's own five digits, 21067 at Lexington
    from_mi: float  # where the river first comes into it


def counties(line, far_mi: float, http=None) -> list[County]:
    """The counties along the river, from the dam down as far as the model goes, each with its flood map. Of 123 dams with a FEMA model on their river 20 have one that leaves the dam's county within 6 miles.
    line: [lon, lat] from the dam down."""
    from ..research import sources
    from ..research.fema_library import miles
    from .fema_study import NoLevels

    share = min(far_mi / max(miles(line), 0.01), 1.0)
    part = substring(LineString([q[:2] for q in line]), 0.0, share, normalized=True).simplify(0.0005)
    try:
        a = sources.nfhl_query(http or sources.Http(), POLITICAL, geometry=json.dumps({"paths": [[[round(x, 5), round(y, 5)] for x, y in part.coords]]}), geometryType="esriGeometryPolyline",
                               outFields="DFIRM_ID,ST_FIPS,CO_FIPS,ANI_TF", returnGeometry="true", maxAllowableOffset=0.0005, geometryPrecision=5)
    except (requests.RequestException, RuntimeError, ValueError) as e:
        raise HecError(f"FEMA's map service did not say which flood maps the river runs through ({type(e).__name__}). Try again later.") from None
    first: dict[tuple[str, str], float] = {}
    for x in a:
        q = x["attributes"]
        if not q.get("DFIRM_ID") or q.get("ANI_TF") == "T":  # an area that the map leaves out: a neighbor's
            continue
        state, own = (re.sub(r"\D", "", str(q.get(k) or "")) for k in ("ST_FIPS", "CO_FIPS"))
        number = state.zfill(2) + own.zfill(3) if state and own else str(q["DFIRM_ID"])[:5]
        area = Polygon()
        for ring in x["geometry"]["rings"]:  # a hole is a ring in a ring
            area = area.symmetric_difference(Polygon(ring).buffer(0)) if len(ring) > 3 else area
        here = area.intersection(part)
        at = min((part.project(Point(c)) for g in getattr(here, "geoms", [here]) for c in getattr(g, "coords", [])), default=None)
        if at is not None:
            k = (str(q["DFIRM_ID"]), number)
            first[k] = min(first.get(k, math.inf), at / part.length * share * miles(line))
    if not first:
        raise NoLevels("FEMA has no digital flood map along this river, so there is nothing to compare the model with.")
    return [County(m, n, round(mi, 2)) for (m, n), mi in sorted(first.items(), key=lambda q: q[1])][:MOST_COUNTIES]


def levels(run, along: list[County], say: Callable[[str], None] = lambda s: None) -> Study:
    """FEMA's cross sections and levels on the river below the dam, out of the flood maps in force of these counties."""
    from . import fema_study

    at, why = folder(run) / "fema_study" / along[0].flood_map, []
    for i, c in enumerate(along):
        try:
            fema_study.fetch(c.flood_map, at, say, fema_study.DATABASE if i == 0 else f"nfhl_{c.flood_map}.zip", c.number)
        except fema_study.NoLevels as e:  # the next county can have some
            why.append(str(e))
    if len(why) == len(along):
        raise fema_study.NoLevels(why[0])
    study = fema_study.study(Reach.of(run).line, at)
    if not study.sections:
        old = f"FEMA's levels on this river are on another datum ({study.datum}) than the lidar and OpenEAP's models, which stand on NAVD 88" if study.datum else "FEMA's flood map has no cross sections with levels on this river below the dam"
        raise fema_study.NoLevels(f"{old}, so there is nothing to compare a model with.")
    return study


def _flow_file(run, study: Study, geometry: Path, epsg: int) -> Path:
    """A steady flow file for a model of the user's that has none: FEMA's flow of the 100-year flood, at the sections where it changes."""
    reach, to = Reach.of(run), projection(epsg)
    river = np.column_stack(to.transform(*np.array([p[:2] for p in reach.line], float).T))
    known = [np.column_stack(to.transform(*np.array(x.line, float)[:, :2].T)) for x in study.sections if len(x.line) > 1]
    reaches = their_model.read(geometry)
    mine = their_model.moved(reaches, their_model.coordinates(reaches, epsg, reach.line[len(reach.line) // 2][:2], known, river), epsg)
    if not (steps := flows(with_nodes(study, place(study, river, epsg), river, epsg, reach.area_at))):
        raise HecError("FEMA's data has no flow of the 100-year flood for this river. Give the model's steady flow file, too.")
    at, lines = {id(x.body): s for s, x, *_ in their_model.along(mine, river)}, ["Flow Title=FEMA's 100-year flow", "Program Version=6.20", "Number of Profiles= 1 ", "Profile Names=100yr"]
    for r in mine:
        last = None
        for i, x in enumerate(r.sections):
            q = flow_at(steps, at[id(x.body)]) if id(x.body) in at else last if last is not None else steps[0][1] if i == 0 else None
            if q is not None and q != last:
                lines += [f"River Rch & RM={r.river:<16},{r.reach:<16},{x.rs:<8}", f"{q:8.0f}"]
                last = q
    out = folder(run) / "given.f01"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def check(run, prog, say: Callable[[str], None] = lambda s: None, model: Optional[tuple[Path, Optional[Path]]] = None, http=None, study: Optional[Study] = None, whose: str = level.FEMAS) -> dict:
    """FEMA's 100-year flood through the project's own river, dam intact and roads open, against FEMA's levels. What comes out is kept, and the gates read it (done).
    The 1D model always runs, a project in 2D runs that too: there both have to agree (Agreement). model: the geometry and the steady flow file of FEMA's own HEC-RAS model, which then becomes part of the project. whose: or the user's own (level.py),
    which can come without a flow file: FEMA's published flow goes through it anyway."""
    reach, v = Reach.of(run), RS.ras(run).values()
    if study is None:
        study = levels(run, counties(from_the_dam(run), float(v["length_mi"]), http), say)
    epsg = int(v["epsg"])
    if model:
        g, f = model
        reaches = their_model.read(g)
        if f is not None and not their_model.discharges(f, reaches) and any(r.sections for r in reaches):
            raise HecError("The flow file has no flow for any cross section in the geometry file, so the two are not of the same model. HEC-RAS's plan file (.p01) names the two that belong together.")
        their_model.save(run, study, [(g, f or _flow_file(run, study, Path(g), epsg))], epsg, reach.line[len(reach.line) // 2][:2])
        level.keep_whose(run, whose, steady=f is not None)
    m = their_model.load(run, epsg)
    given, far, mark = {"theirs": (m.reaches, m.flows)} if m else {}, float(v["length_mi"]), river_mark(run)

    ways = {"1d": run_1d(run, study, prog, say, http, farthest_mi=far, used=v["method"] == "1d", **given, **({"stood": their_model.stood(run)} if m else {}))}  # the model as its dam failure has it. In 2D this one only shows that FEMA's files are the right ones
    if m and ways["1d"].get("stood"):
        their_model.keep_stood(run, ways["1d"]["stood"])
    if m and (sc := run.cache.pop(HELD, None)) is not None and river_mark(run) == mark:  # tables that came out right only in another way: the floods of the project begin with that way
        their_model.keep_alone(run, sc)
        mark = river_mark(run)
    counted, odd = {(x["xs"], x["fema_ft"]) for x in ways["1d"]["table"] if x["counts"]}, []
    if m and v["method"] == "1d":
        from . import fema_model

        own, odd = fema_model.with_its_own_lengths(run), their_model.odd_lengths(m.reaches, np.column_stack(projection(epsg).transform(*np.array([p[:2] for p in reach.line], float).T)))
        for x in ways["1d"]["table"] if their_model.fits(run) else ():
            was = own.get((x["xs"], x["fema_ft"]), x.get("steady_ft", x["model_ft"]))
            if abs(was - x["model_ft"]) > float(run.limits["fema_validation"]["wsel_diff_warn_ft"]):
                x["own_lengths_ft"] = was
    if v["method"] == "2d":
        ways["2d"] = run_2d(run, study, prog, say, http, farthest_mi=far, flow_along=ways["1d"]["flow_along"] if m else None, **given)
    rows = [{"way": k, **{n: x[n] for n in KEPT if n in x}} for k, r in ways.items() for x in r["table"] if (x["xs"], x["fema_ft"]) in counted]
    held_up = sum(abs(x.get("moves_with_the_end_ft", 0.0)) >= HELD_BY_THE_END_FT and not x.get("above_their_model") for x in ways["1d"]["table"])
    said = {"mark": mark, "when": datetime.now().isoformat(timespec="minutes"), "method": v["method"], "solver": ways["1d"]["solver"], "stream": study.stream, "source": study.source, "their_model": m is not None, "whose": level.whose(run), "sections": len(counted),
            **({"at_the_end": held_up} if held_up else {}), **({"calm": len(x)} if m and (x := their_model.calm(run)) else {}), **({"odd_lengths": odd} if odd else {}),
            **({"above_the_roads": x} if (x := ways["1d"].get("above_the_roads")) else {}), "table": rows}
    (folder(run) / CHECKED).write_text(json.dumps(said, indent=1), encoding="utf-8")
    return said


KEPT = ("xs", "river_mile", "fema_ft", "model_ft", "diff_ft", "approximate", "fema_cfs", "named_cfs", "own_lengths_ft", "steady_ft", "swings_ft")  # what stays of each section compared


def done(run) -> Optional[dict]:
    """The last check of this project, "old": True where the river in the model has changed since. None: never checked."""
    try:
        d = json.loads((folder(run) / CHECKED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        return {**d, "old": d["mark"] != river_mark(run)}
    except HecError:
        return {**d, "old": True}


def by_an_older_one(run) -> bool:
    """Whether the last check is old only because an older OpenEAP made it, which built the model in another way: nothing else in the river has changed since."""
    d = done(run)
    try:
        return d is not None and d["old"] and d["mark"] in [river_mark(run, b) for b in range(1, ras_model.BUILT)]
    except HecError:
        return False


@dataclass(frozen=True)
class Agreement:
    """How well a model's levels agree with FEMA's. rows: those of a comparison, each with "diff_ft", "xs", "river_mile" and, in OpenEAP's own, "way"; limits: gate_limits.yaml, fema_validation."""
    rows: list
    limits: dict

    @property
    def ways(self) -> dict[str, list]:
        """The rows of the 1D and of the 2D model. A project in 2D is held against both."""
        return {k: [x for x in self.rows if x.get("way", "") == k] for k in dict.fromkeys(x.get("way", "") for x in self.rows)}

    @property
    def match_ft(self) -> float:
        return float(self.limits["wsel_diff_warn_ft"])

    @property
    def needed(self) -> str:
        return f"{100 * self.limits['share_within']:.0f}%"

    @property
    def few(self) -> bool:
        return min(map(len, self.ways.values()), default=0) < FEWEST

    @property
    def validated(self) -> bool:
        return not self.few and all(_close(x, self.match_ft) >= self.limits["share_within"] * len(x) - 1e-9 for x in self.ways.values())

    @property
    def approximate(self) -> bool:
        """Most of the sections compared belong to an approximate study."""
        return 2 * sum(bool(x.get("approximate")) for x in self.rows) > len(self.rows)

    @property
    def worst(self) -> dict:
        return _worst(self.rows)

    def in_words(self) -> str:
        """How many sections are close, and the largest difference with its place: up to a fifth of the sections of a validated model can be off by any amount."""
        return "; ".join((f"in {k.upper()} " if k else "") + f"{_close(x, self.match_ft)} of {len(x)} sections ({_percent(x, self.match_ft)}) within {self.match_ft:g} ft, "
                         + " and ".join(f"{_percent(x, ft)} within {ft:g} ft" for ft in SHOWN_FT) + f", the largest difference {_at(_worst(x))}" + _apart(x) for k, x in self.ways.items())


APPROXIMATE = "FEMA's study of this river is an approximate one (zone A on the flood map). FEMA made it without a survey of the channel or the bridges, so its levels are rougher than those of a detailed study."


def other_flows(rows: list, validated: bool) -> str:
    """Says where HEC-RAS takes other flows than the model's flow file names, because they stand out of order there (their_model.entry_at). validated: the model gives FEMA's levels, so they came out of HEC-RAS the same way."""
    off = [x for x in rows if x.get("named_cfs")]
    if not off:
        return ""
    x, less = max(off, key=lambda x: abs(x["named_cfs"] - x["fema_cfs"])), sum(x["fema_cfs"] < x["named_cfs"] for x in off)
    than, there = ("smaller", "lower there than") if less == len(off) else ("larger", "higher there than") if not less else ("other", "not")
    return (f"At {len(off)} of these sections HEC-RAS takes {than} flows than the model's own flow file names, for example at mile {x['river_mile']:.1f} (section {x['xs']}) {x['fema_cfs']:,} cfs and not {x['named_cfs']:,} cfs: "
            "the flows stand out of order in that file, and HEC-RAS then passes over some of them without a word. OpenEAP compares with the flows that HEC-RAS takes."
            + (f" FEMA's published levels fit these flows, so they are {there} those of the flood that the study names. The sections, the bridges and the roughness are confirmed all the same." if validated else ""))


def fitted(rows: list, calm: int = 0, odd: Sequence[dict] = ()) -> str:
    """Says where a level is another one than in FEMA's own model in steady flow, because the model has the lengths beside the channel and the solver that a dam failure needs (their_model._fit, their_friction.py). calm: at so many sections it has the ground beside the stream in another way, too.
    odd: FEMA's sections with a length that is hardly meant (their_model.odd_lengths). Where one is near, it is the likely reason."""
    off = [x for x in rows if x.get("own_lengths_ft") is not None]
    still = (f"At {calm} of FEMA's sections ground beside the stream carries only the water above its rim, because HEC-RAS did not get through the dam failure with FEMA's own setting there. " if calm else "")
    if not off:
        return still.strip()
    by = lambda x: x["model_ft"] - x["own_lengths_ft"]  # noqa: E731
    x = max(off, key=lambda x: abs(by(x)))
    near = min(odd, key=lambda q: abs(q["river_mile"] - x["river_mile"]), default=None)
    slip = (f" FEMA's file has {near['beside_ft']:,.0f} ft beside the channel at its section {near['xs']} there, where the channel runs {near['channel_ft']:,.0f} ft. That looks like a slip in the file, and it may be all that holds FEMA's level up."
            if near and abs(near["river_mile"] - x["river_mile"]) * FT_PER_MI <= SLIP_FT and by(x) < 0 else "")
    return ("OpenEAP has fitted the lengths of FEMA's sections beside the channel to the ground, and the roughness so that FEMA's flood loses as much height in the solver of the dam failure as in FEMA's own model. With FEMA's own lengths the sections would hold more or less water than the valley does, which makes no difference for a steady flood but a large one for a "
            f"dam failure. " + still + f"With these changes the level of FEMA's flood differs from the one in FEMA's own model by more than half a foot at {len(off)} of these sections, most of all at mile {x['river_mile']:.1f} (section {x['xs']}), by {by(x):+.1f} ft.{slip}")


def roads(rows: Sequence[Sequence]) -> str:
    """Says above which road the solver of a dam failure has the flood at another level than FEMA's own model (held.above_the_roads)."""
    if not rows:
        return ""
    rs, s, off = max(rows, key=lambda q: abs(q[2]))
    return (f"Above {'one' if len(rows) == 1 else len(rows)} of FEMA's bridges and culverts the solver of the dam failure has this flood at another level than FEMA's own model, {'most of all ' if len(rows) > 1 else ''}at mile {s / FT_PER_MI:.1f} (section {rs}), "
            f"by {off:+.1f} ft.")


def _close(rows: list, ft: float) -> int:
    return sum(abs(x["diff_ft"]) <= ft for x in rows)


def _percent(rows: list, ft: float) -> str:
    """Rounded down: 79.6% is not 80%."""
    return f"{100 * _close(rows, ft) // len(rows)}%"


def _worst(rows: list) -> dict:
    return max(rows, key=lambda x: abs(x["diff_ft"]))


def _apart(rows: list) -> str:
    """Levels so far apart that no flood model can be the reason. One of FEMA's files in Ohio lies 85 ft under FEMA's levels."""
    m = float(np.median([x["diff_ft"] for x in rows])) if rows else 0.0
    return f", and in the middle the two lie {abs(m):,.0f} ft apart, which is no error of a flood model: one of them has another datum or unit of length, or belongs to another river" if abs(m) > APART_FT else ""


def _at(x: dict) -> str:
    return f"{x['diff_ft']:+.1f} ft at mile {x['river_mile']:.1f} (FEMA's section {x['xs']})"


def rule(limits: dict) -> str:
    """When OpenEAP calls a river validated."""
    return (f"OpenEAP calls the river in a model validated only when at least {100 * limits['share_within']:.0f}% of the cross sections of FEMA's study that were compared, and no fewer than {FEWEST} of them in all, "
            f"have its 100-year level within {limits['wsel_diff_warn_ft']:g} ft.")


SOLVER = {"unsteady": " These levels come from the solver that a dam failure runs on, with FEMA's flow held in it until the river stands still.",
          "steady": " HEC-RAS did not hold FEMA's flow in the solver that a dam failure runs on. So these are levels of its steady flow, which counts the friction over the plain in another way."}


def in_steady_flow(rows: list[dict], limits: dict) -> str:
    """How close the levels are in steady flow, where those of the dam failure's solver don't pass and these would. FEMA's levels come out of steady flow. Above a
    highway's culvert on a creek in South Carolina (SC01285) the solver of a dam failure has the water 1.9 ft higher: 53 of 55 sections are within half a foot in steady flow there, and 47 in that solver."""
    was = [{**x, "diff_ft": x["steady_ft"] - x["fema_ft"]} for x in rows if x.get("steady_ft") is not None]
    if not was or Agreement(rows, limits).validated or not Agreement(was, limits).validated:
        return ""
    return f" In steady flow, as FEMA computes its levels, {_close(was, float(limits['wsel_diff_warn_ft']))} of {len(was)} are that close on the same cross sections."


def swinging(rows: list) -> str:
    """Says where HEC-RAS's level went up and down although FEMA's flow stood still (held.swinging)."""
    if not (off := [x for x in rows if x.get("swings_ft")]):
        return ""
    x = max(off, key=lambda x: x["swings_ft"])
    return (f"At {len(off)} of these sections HEC-RAS's level never came to rest in that solver although the flow stood still. It went up and down by up to {x['swings_ft']:.1f} ft (mile {x['river_mile']:.1f}, section {x['xs']}), as it does above a "
            "steep drop of the bed. There the level farthest from FEMA's counts.")


LONGER = "Where FEMA's study goes on farther down the river, a longer model can tell: \"Length of river modeled\" on the HEC-RAS list."


def in_words(d: dict, limits: dict) -> str:
    """What a check has found, for people. limits: gate_limits.yaml, fema_validation."""
    if not d["table"]:
        return f"FEMA's levels were compared with this model, but no section of FEMA's says anything about it: at all of them the level comes from the model's lower end. {LONGER}"
    miles, at, one = [x["river_mile"] for x in d["table"]], "your own" if d.get("whose") == level.YOURS else "FEMA's own", [x for x in d["table"] if x.get("way", "1d") == "1d"]
    return (f"FEMA's 100-year flood, sent through this river with the dam intact and the roads open, against FEMA's levels from mile {min(miles):.1f} to mile {max(miles):.1f}: {Agreement(d['table'], limits).in_words()}."
            + (SOLVER.get(d.get("solver", ""), "") if d.get("method") == "1d" else "") + in_steady_flow(one, limits)
            + (f" The channel, the bridges and the roughness there come from {at} model." if d["their_model"] else "") + (f" {APPROXIMATE}" if Agreement(d["table"], limits).approximate else "")
            + "".join(f" {said}" for said in (swinging(one), other_flows(one, Agreement(d["table"], limits).validated), fitted(one, d.get("calm", 0), d.get("odd_lengths", ())),
                                                roads(d.get("above_the_roads", ()))) if said)
            + (f" At {n} more sections the level comes from the model's lower end, so they say nothing. {LONGER}" if (n := d.get("at_the_end")) and Agreement(d["table"], limits).few else ""))
