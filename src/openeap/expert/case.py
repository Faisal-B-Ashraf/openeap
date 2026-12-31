"""Measure a finished HEC-RAS plan from the result file HEC-RAS writes (.p##.hdf), whoever made the model.

Everything comes out in feet, cubic feet per second, acre-feet and hours. What a file does not hold stays None or NaN; reading never fails
because one group is missing. A `Case` is small (some 25 places down the valley), so thousands of them can be kept to learn from.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Collection, Iterable, Optional

import numpy as np
from shapely import LineString, STRtree

from ..hec import falls, road_tables, slots
from ..hec.ras_read import HYDRO, STEP_LINE, UNSOLVED_FT, Cuts, Mesh as Cells, above_roads, first_water, inside, left_row, swinging, through_structures, unsolved, volume_error
from ..hec.still import mean_n
from . import friction, geometry, ridges
from .texts import boundaries, breaches, clock, first_flows, start_levels, value, window

BASE = "Results/Unsteady/Output/Output Blocks/Base Output"
SERIES = f"{BASE}/Unsteady Time Series"
PLACES = 25  # places down the valley where flow, level and size of the stream are kept
LATE, NEAR_FT = 6, 0.5  # the levels that a 1D run wrote last, and how close to them something has to lie to have to do with its end
OFTEN_S = 30.0  # HEC-RAS's hydrographs at the dam can be written every few seconds; they are kept about this far apart
WET_FT = 0.1
MEETS_FT = 40.0  # a cross section that begins so close past the end of another one
BANK_FOOT = 2.5  # how far the slope of a road's bank reaches out, times its height
FT = 0.3048
CFS = 0.028316846592
ACFT = 1233.4818375


@dataclass
class Case:
    """One finished run, measured."""
    program: str = ""
    kind: str = ""  # "2d", "1d" or "hms"
    title: str = ""
    finished: Optional[bool] = None
    messages: str = ""
    plan: dict = field(default_factory=dict)  # computation settings
    dam: dict = field(default_factory=dict)  # the dam and its breach as the model has them
    reservoir: dict = field(default_factory=dict)
    mesh: dict = field(default_factory=dict)  # the 2D mesh or the cross sections
    ends: dict = field(default_factory=dict)  # what flows in and out at the edges
    quality: dict = field(default_factory=dict)  # HEC-RAS's own error numbers
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))  # hours from the start of the run
    series: dict[str, np.ndarray] = field(default_factory=dict)  # over time: pool, tail, dam_flow, breach_flow, breach_width, breach_bottom, out_flow, in_flow; and often_t (hours), often_flow, often_pool, often_mean (the average flow between each two)
    s: np.ndarray = field(default_factory=lambda: np.zeros(0))  # feet along the water's path below the dam
    along: dict[str, np.ndarray] = field(default_factory=dict)  # by place: bed, top, q_peak, t_peak, area, width, n, ...
    flow: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # time by place
    level: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    known: dict = field(default_factory=dict)  # what is known about the dam from elsewhere (context.py)
    gaps: list[str] = field(default_factory=list)  # what could not be read

    @property
    def comes_in(self) -> Optional[np.ndarray]:
        """The flood that comes into the reservoir from above, cfs at each output. None where HEC-RAS did not write it. HEC-RAS counts as inflow too what runs back through the breach once the valley stands
        higher than the emptied reservoir: 20,000 cfs at a dam in Iowa, twice the storm's own flood. That is taken off here."""
        into, out = self.series.get("pool_in"), self.series.get("dam_flow")
        return into if into is None or out is None or len(out) != len(into) else np.maximum(into - np.maximum(-out, 0.0), 0.0)

    def save(self, path: Path) -> None:
        arrays = {"t": self.t, "s": self.s, "flow": self.flow, "level": self.level, **{f"series/{k}": v for k, v in self.series.items()},
                  **{f"along/{k}": v for k, v in self.along.items()}}
        meta = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("t", "s", "flow", "level", "series", "along")}
        np.savez_compressed(path, meta=np.array(json.dumps(meta, default=_plain)), **{k: np.asarray(v, "float32") for k, v in arrays.items()})

    @classmethod
    def load(cls, path: Path) -> "Case":
        with np.load(path) as f:
            c = cls(**json.loads(str(f["meta"])))
            for k in f.files:
                a = f[k].astype(float) if k != "meta" else None
                if k in ("t", "s", "flow", "level"):
                    setattr(c, k, a)
                elif k.startswith("series/"):
                    c.series[k[7:]] = a
                elif k.startswith("along/"):
                    c.along[k[6:]] = a
        return c


def _plain(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):  # numpy's True and False, too: as text both count as true
        return x.item()
    return str(x)


def text(v: Any) -> str:
    if isinstance(v, np.ndarray):
        v = v.ravel()[0] if v.size else ""
    return (v.decode(errors="replace") if isinstance(v, bytes) else str(v)).strip()


def number(v: Any) -> Optional[float]:
    try:
        if isinstance(v, np.ndarray):
            v = v.ravel()[0]
        x = float(v.decode() if isinstance(v, bytes) else v)
    except (TypeError, ValueError, IndexError):
        return None
    return x if math.isfinite(x) and abs(x) < 1e30 else None


def station(v: Any) -> Optional[float]:
    """A river station as a number. "5.39*" is an interpolated section, and a model that was made longer at its lower end has negative ones."""
    m = re.search(r"-?(?:\d+\.?\d*|\.\d+)", text(v))
    return float(m[0]) if m else None


def seconds(v: Any) -> Optional[float]:
    """HEC's words for an interval (5SEC, 0.5SEC, 1MIN, 2HOUR) in seconds."""
    m = re.match(r"\s*([\d.]+)\s*(SEC|MIN|HOUR|DAY)", text(v).upper())
    return float(m.group(1)) * {"SEC": 1, "MIN": 60, "HOUR": 3600, "DAY": 86400}[m.group(2)] if m else None


def hours_of(v: Any) -> Optional[float]:
    """HEC's running time 00:01:34 in seconds."""
    m = re.match(r"\s*(?:(\d+):)?(\d+):(\d+)(?:\.\d+)?", text(v))
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None


# ------------------------------------------------------------------ HEC-RAS


class Reader:
    """One open result file, with the lengths, flows and volumes turned to US units."""

    def __init__(self, f, path: Optional[Path] = None):
        self.f, self.path = f, path
        g = f.get("Geometry")
        self.si = g is not None and text(g.attrs.get("SI Units", "False")) == "True"
        self.ft = 1 / FT if self.si else 1.0
        self.cfs = 1 / CFS if self.si else 1.0
        self.acft = 1000.0 * 1000 / ACFT / 1000 if self.si else 1.0  # SI models keep storage in 1000 m3
        self.c = Case(kind="")

    def beside(self, kind: str) -> str:
        """The text of the plan's own file of this kind (Plan, Flow, Geometry), which stands beside the result file; empty when it does not."""
        a = self.f["Plan Data/Plan Information"].attrs if "Plan Data/Plan Information" in self.f else {}
        p = self.path.parent / text(a.get(f"{kind} Filename", "")) if self.path and text(a.get(f"{kind} Filename", "")) else None
        return p.read_text(errors="replace") if p is not None and p.is_file() else ""

    def get(self, path: str):
        x = self.f.get(path)
        return None if x is None else (x[()] if hasattr(x, "shape") else x)

    @cached_property
    def levels(self) -> np.ndarray:
        """The water level at each 1D cross section through the run, in feet. Right above a road it is that of the pond there, see ras_read.above_roads."""
        h = self.f[f"{SERIES}/Cross Sections/Water Surface"][()].astype(float)
        for i, level in above_roads(self.f).items():
            h[:, i] = np.fmax(h[:, i], level)
        return h * self.ft


class Absent(KeyError):
    """The model or its results have no such part, as in a model without a dam. That is no mistake."""


def read_ras(hdf: Path, known: Optional[dict] = None) -> Case:
    """Measure one HEC-RAS plan. known: what is known about the dam and its river from elsewhere (context.py). The model's ground is held against it. Raises OSError when the file cannot be opened at all."""
    import h5py

    with h5py.File(hdf, "r") as f:
        r = Reader(f, Path(hdf))
        c = r.c
        c.known = known or {}
        for step in (_plan, _time, _dam, _has, _reservoir, _two, _beside, _one, _narrow, _behind, _still, _room, _ends, _held, _friction, _quality, _switches, _since):
            try:
                step(r)
            except Absent as e:
                c.gaps.append(f"{step.__name__[1:]}: {e.args[0]}")
            except (KeyError, ValueError, IndexError, TypeError, AttributeError) as e:
                c.gaps.append(f"read {step.__name__[1:]}: {type(e).__name__}: {e}")
    return c


def _plan(r: Reader) -> None:
    f, c = r.f, r.c
    a = f["Plan Data/Plan Information"].attrs if "Plan Data/Plan Information" in f else {}
    p = f["Plan Data/Plan Parameters"].attrs if "Plan Data/Plan Parameters" in f else {}
    res = f["Results/Unsteady"].attrs if "Results/Unsteady" in f else {}
    c.program, c.title = text(res.get("Program Version", "HEC-RAS")), text(a.get("Plan Name", ""))
    m = r.get("Results/Summary/Compute Messages (text)")
    c.messages = text(m) if m is not None else ""
    more = r.path.with_suffix(".PostProcessError.txt")
    if more.exists():
        c.messages += "\n" + more.read_text(encoding="cp1252", errors="replace")
    s = f["Results/Unsteady/Summary"].attrs if "Results/Unsteady/Summary" in f else {}
    said = text(s.get("Solution", ""))
    c.finished = said == "Unsteady Finished Successfully" if said else None
    eq = text(p.get("2D Equation Set", ""))
    c.plan = {"step_s": seconds(a.get("Computation Time Step Base", "")), "output_s": seconds(a.get("Base Output Interval", "")), "equation": eq.lower().replace("swe-", "full ").replace("dwe", "diffusion") or None,
              "method_1d": text(p.get("1D Methodology", "")).lower() or None, "theta": number(p.get("2D Theta")), "ws_tol_ft": number(p.get("2D Water Surface Tolerance")), "sa_tol_ft": number(p.get("1D Storage Area Elevation Tolerance")),
              "max_iterations": number(p.get("2D Maximum Iterations")), "link_iterations": number(p.get("1D-2D Maximum Iterations")), "theta_1d": number(p.get("1D Theta")),
              "friction": text(p.get("Friction Slope Average Method (XS)", "")).lower() or None, "structure_factor": number(p.get("1D-2D IS Stablity Factor")),
              "submergence": number(p.get("1D-2D Weir Flow Submergence Decay Exponent")), "ran_s": hours_of(s.get("Computation Time Total", "")), "window": text(a.get("Time Window", "")), "begins": text(a.get("Simulation Start Time", "")),
              "solution": said, "unstable_at": number(s.get("Time Solution Went Unstable")), "si": r.si}
    if "Computation Time Step Max Courant" in a:  # the interval adjusts itself
        c.plan.update({k: number(a.get(f"Computation Time Step {name}")) for k, name in (("courant_max", "Max Courant"), ("courant_min", "Min Courant"), ("double_after", "Count To Double"),
                                                                                          ("doublings", "Max Doubling"), ("halvings", "Max Halving"))})
    if c.plan["equation"] and "diffusion" not in c.plan["equation"] and "full" not in c.plan["equation"]:
        c.plan["equation"] = "diffusion" if "diff" in c.plan["equation"] else c.plan["equation"]
    closed = r.get("Plan Data/Encroachments/Attributes")
    if "Plan Data/Encroachments" in f:  # a floodway study: the plan closes the ground beside the river on purpose
        c.plan.update(closed=int((closed["Method"] > 0).sum()) if closed is not None and "Method" in (closed.dtype.names or ()) else 0, base_plan=text(f["Plan Data/Encroachments"].attrs.get("Base Plan Filename", "")))


def _time(r: Reader) -> None:
    t = r.get(f"{SERIES}/Time")
    if t is None:
        raise Absent("no results over time")
    r.c.t = t.astype(float) * 24.0
    r.c.t = r.c.t - r.c.t[0]


def _columns(x) -> list[str]:
    u = x.attrs.get("Variable_Unit")
    u = u if u is not None else x.attrs.get("Variables")
    return [text(q[0]) for q in u] if u is not None else []


def _between_basins(r: Reader, name: str) -> bool:
    """Whether a connection only lets water from one storage area to the next, as between the ponds of a floodplain."""
    at, basins = r.get("Geometry/Structures/Attributes"), r.get("Geometry/Storage Areas/Attributes")
    if at is None or basins is None or "Connection" not in at.dtype.names:
        return False
    names = {text(a["Name"]) for a in basins}
    return any(text(a["Connection"]) == name.strip() and text(a["US SA/2D"]) in names and text(a["DS SA/2D"]) in names for a in at)


def _cells_along(g, ft: float, side: str) -> list[tuple[float, float, int]]:
    """(from, to, cell): the cells that HEC-RAS itself ties to each stretch of a connection, on its lower side ("Tailwater Cells") or on its upper one. None where a storage area lies there."""
    s = g.get("HW TW Segments")
    if s is None or not {"HW TW Station", side} <= set(s):
        return []
    at, cells = s["HW TW Station"][()].astype(float) * ft, [text(x).split() for x in s[side][()]]
    if len(at) != len(cells) + 1 or not all(x and x[-1].isdigit() for x in cells):
        return []
    return [(float(a), float(b), int(x[-1])) for a, b, x in zip(at[:-1], at[1:], cells)]


def _dam(r: Reader) -> None:
    """The structure that breaches or, when none does, the one that lets the reservoir's water out: not a road further down, which can carry more water than the dam."""
    f, c = r.f, r.c
    found = []
    meshes = tuple(f"{k} " for k in f.get(f"{SERIES}/2D Flow Areas") or {})
    miles = lambda name: station(name.split()[-1]) or 0.0  # noqa: E731 - the river station, the last word of an inline structure's name
    for group, where in ((f"{SERIES}/SA 2D Area Conn", "connection"), (f"{SERIES}/Inline Structures", "inline")):
        for name in f.get(group) or {}:
            g = f[group][name]
            if not hasattr(g, "keys"):
                continue
            v = next((g[k] for k in ("Structure Variables", "Total Flow") if k in g), None)
            q = np.nan_to_num(v[()].astype(float)).reshape(len(c.t), -1) if v is not None else None
            if q is None:
                continue
            if where == "connection" and "Breaching Variables" not in g and _between_basins(r, name):
                continue
            found.append(("Breaching Variables" in g, float(np.abs(q[:, 0]).max()), where, name, g, v, q))
    up = max((miles(x[3]) for x in found if x[2] == "inline"), default=0.0)
    if not found:
        raise Absent("no dam (no connection or inline structure with results)")
    group_of = {"connection": "SA 2D Area Conn", "inline": "Inline Structures"}
    found.sort(key=lambda x: (x[0], miles(x[3]) == up if x[2] == "inline" else not (meshes and x[3].startswith(meshes)), x[1]), reverse=True)
    broken, _, where, name, g, v, q = found[0]
    cols = _columns(v)
    col = lambda word: next((i for i, k in enumerate(cols) if k == word), None)  # noqa: E731
    flow = q[:, col("Total Flow") if col("Total Flow") is not None else 0] * r.cfs
    c.series["dam_flow"] = flow
    for key, word in (("pool", "Stage HW"), ("tail", "Stage TW")):
        if col(word) is not None:
            c.series[key] = q[:, col(word)] * r.ft
    c.dam = {"name": name.strip(), "where": where, "breach": bool(broken), "structures": [x[3].strip() for x in found]}
    if "pool" in c.series:  # HEC-RAS holds this water against the trigger of the breach. In 1D it stands a little lower than the lake, which is what "pool" becomes further down
        c.dam["above_ft"] = float(np.nanmax(c.series["pool"]))
    r.below, r.above = (_cells_along(g, r.ft, f"{side}water Cells") if where == "connection" else [] for side in ("Tail", "Head"))
    if broken:
        b = g["Breaching Variables"]
        w, cols = b[()].astype(float), _columns(b)
        i = {k: n for n, k in enumerate(cols)}
        wide, low = np.nan_to_num(w[:, i.get("Bottom-Width", 2)]), w[:, i.get("Bottom-Elevation", 3)]
        open_ = (wide > 0) | (np.isfinite(low) & (low != 0.0))  # a V has no width at its bottom, only a bottom
        for key, word, k in (("breach_width", "Bottom-Width", r.ft), ("breach_bottom", "Bottom-Elevation", r.ft), ("breach_flow", "Breach Flow", r.cfs), ("breach_top", "Top-Elevation", r.ft)):
            if word in i:
                c.series[key] = np.nan_to_num(w[:, i[word]], nan=0.0 if key in ("breach_width", "breach_flow") else np.nan) * k
        for key, word in (("pool", "Stage HW"), ("tail", "Stage TW")):
            if word in i and key not in c.series:
                c.series[key] = w[:, i[word]] * r.ft
        at = number(b.attrs.get("Breach at Time (Days)"))
        flowing = np.flatnonzero(open_ | (c.series.get("breach_flow", np.zeros(len(c.t))) > 0))
        t0 = float(r.get(f"{SERIES}/Time")[0]) * 24.0
        c.dam["breach_hr"] = at * 24.0 - t0 if at is not None else (float(c.t[max(flowing[0] - 1, 0)]) if len(flowing) else None)
        c.dam["breach_center_ft"] = _scale(number(b.attrs.get("Centerline Breach")), r.ft)
        if open_.any():
            lowest = float(np.nanmin(np.where(open_, low, np.nan)))
            c.dam.update(bottom_width_ft=float(wide[np.argmax(np.abs(wide) * open_)]) * r.ft, left_slope=float(w[-1, i.get("Left Side Slope", 4)]), right_slope=float(w[-1, i.get("Right Side Slope", 5)]),
                         bottom_ft=lowest * r.ft)
            full = np.flatnonzero(open_ & (np.abs(wide) >= 0.999 * np.abs(wide).max()) & (low <= lowest + 0.01 / r.ft))
            if c.dam["breach_hr"] is not None and len(full):
                c.dam["formed_hr"] = max(float(c.t[full[0]]) - c.dam["breach_hr"], 0.0)
    _often(r, f"{group_of[where]}/{name}")
    _structure(r, name)
    own = breaches(r.beside("Plan"))
    b = next((b for b in own if b["name"] and b["name"] in name or b["rs"] and b["rs"] in name.split()), own[0] if len(own) == 1 else None)
    if b:
        c.dam["set"] = {k: (_scale(v, r.ft) if k.endswith("_ft") else v) for k, v in b.items() if k not in ("river", "reach", "rs", "on", "name")}
        own, began = c.dam["set"], c.dam.get("breach_hr")
        if own.get("method") not in (None, "own values"):  # the water sets the pace, and the hours and the progression in the file stand there unused. The last tenth of the width can take days
            own.update(hours=None, progress=None)
            wide = np.flatnonzero(c.series.get("breach_width", np.zeros(0)) >= 0.9 * (c.dam.get("bottom_width_ft") or math.inf))
            if len(wide) and began is not None:
                c.dam["formed_hr"] = max(float(c.t[wide[0]]) - began, 0.0)
        if began is not None and own.get("method") in (None, "own values") and None not in (own.get("width_ft"), own.get("bottom_ft"), own.get("hours")) and began + own["hours"] > c.t[-1]:
            c.dam.update(bottom_width_ft=own["width_ft"], bottom_ft=own["bottom_ft"], cut_off=True, **{k: own[k] for k in ("left_slope", "right_slope") if own.get(k) is not None})  # the run stops while the breach still grows
            c.dam.pop("formed_hr", None)


def _often(r: Reader, dam: str) -> None:
    """The flow at the dam from HEC-RAS's hydrographs, which can be written more often than the maps: its peak, and flow and pool about every OFTEN_S."""
    t, v = r.get(f"{HYDRO}/Time"), r.f.get(f"{HYDRO}/{dam}/Structure Variables")
    if t is None or v is None or len(t) != len(v) or len(t) < 3:
        return
    names, v = _columns(v), np.nan_to_num(v[()].astype(float)).reshape(len(t), -1)
    q = v[:, names.index("Total Flow") if "Total Flow" in names else 0] * r.cfs
    hours, i = (t - t[0]).astype(float) * 24.0, int(q.argmax())
    every = float(np.median(np.diff(hours)))
    r.c.dam["often"] = {"every_s": every * 3600.0, "peak_cfs": float(q[i]), "peak_hr": float(hours[i])}
    if "Stage HW" not in names or len(r.c.t) < 2 or every > 0.6 * float(np.median(np.diff(r.c.t))):
        return
    k = np.arange(0, len(t), max(round(OFTEN_S / 3600.0 / every), 1))
    ran = np.r_[0.0, np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(hours))][k]
    r.c.series.update(often_t=hours[k], often_flow=q[k], often_mean=np.diff(ran) / np.maximum(np.diff(hours[k]), 1e-9), often_pool=v[k, names.index("Stage HW")] * r.ft)


def _scale(v: Optional[float], k: float) -> Optional[float]:
    return None if v is None else v * k


def _structure(r: Reader, name: str) -> None:
    """The dam's crest, coefficient and neighbours from the geometry."""
    at, info = r.get("Geometry/Structures/Attributes"), r.get("Geometry/Structures/Table Info")
    if at is None:
        return
    d, names = r.c.dam, at.dtype.names
    for i, a in enumerate(at):
        here = [text(a[k]) for k in ("Connection", "Groupname", "RS", "Node Name") if k in names]
        if not any(name.strip() == h or (h and h in name) for h in here):
            continue
        d.update(up=text(a["US SA/2D"]), down=text(a["DS SA/2D"]), weir_coef=number(a["Weir Coef"]), top_width_ft=_scale(number(a["Weir Width"]), r.ft), culverts=int(a["Culvert Groups"]), gates=int(a["Gate Groups"]))
        p = r.get("Geometry/Structures/Profile Data")
        if info is not None and p is not None:
            k, n = int(info[i]["Centerline Profile (Index)"]), int(info[i]["Centerline Profile (Count)"])
            if n >= 2:
                q = p[k:k + n].astype(float) * r.ft
                d.update(crest=q.tolist() if n <= 400 else q[np.linspace(0, n - 1, 400).astype(int)].tolist())
        ci, cp = r.get("Geometry/Structures/Centerline Info"), r.get("Geometry/Structures/Centerline Points")
        if ci is not None and cp is not None:
            r.line = cp[int(ci[i][0]):int(ci[i][0]) + int(ci[i][1])].astype(float)
        return


def _has(r: Reader) -> None:
    """What the model is made of, as far as versions of HEC-RAS have trouble with it (versions.py)."""
    f, c, out = r.f, r.c, set()
    a = f["Plan Data/Plan Information"].attrs if "Plan Data/Plan Information" in f else {}
    p = f["Plan Data/Plan Parameters"].attrs if "Plan Data/Plan Parameters" in f else {}
    if "Computation Time Step Max Courant" in a:
        out.add("adjusting_step")
    if (np.atleast_1d(p.get("2D Cores (per mesh)", 1)) != 1).any():
        out.add("several_cores")
    areas = r.get("Geometry/2D Flow Areas/Attributes")
    if areas is not None and len(areas):
        out |= {"several_areas"} if len(areas) > 1 else set()
        out |= {"over_500000_cells"} if "Cell Count" in areas.dtype.names and int(np.max(areas["Cell Count"])) > 500_000 else set()
    if "Geometry/Boundary Condition Lines/Attributes" in f and any(text(x["Type"]) for x in r.get("Geometry/Boundary Condition Lines/Attributes")):
        out.add("inflow_2d")
    at = r.get("Geometry/Structures/Attributes")
    for x in at if at is not None else []:
        on = lambda k: k in at.dtype.names and bool(int(x[k]))  # noqa: E731, B023
        if "2D" not in (text(x["US Type"]), text(x["DS Type"])):
            out.add("structure_1d")
            continue
        out |= {"structure_2d", *(["bridge_2d"] if "ridge" in text(x["Mode"]) else []), *(["culvert_2d"] if on("Culvert Groups") else []), *(["gate_2d"] if on("Gate Groups") else []),
                *(["overflow_2d_equation"] if on("Use 2D for Overflow") else []), *(["energy_headwater"] if not on("Use WS for Weir Reference") else [])}
        if c.dam.get("breach") and text(x["Connection"]) and text(x["Connection"]) in c.dam["name"] and on("Use 2D for Overflow"):
            out.add("breach_2d_equation")
    if c.dam.get("breach"):
        out |= {"breach", *([f"breach_{c.dam['set']['method']}"] if (c.dam.get("set") or {}).get("method") in ("simplified", "dlbreach") else [])}
    if r.path is not None and len(list(r.path.parent.glob(r.path.name.split(".")[0] + ".p[0-9][0-9]"))) > 1:
        out.add("several_plans")
    c.plan["has"] = sorted(out)


def _above_the_reach(r: Reader, reach: str) -> Optional[str]:
    """The storage area that a reach begins at. reach: a text that starts with its river and its name, such as the name of an inline structure."""
    at = r.get("Geometry/River Centerlines/Attributes")
    for a in at if at is not None and "US Name" in at.dtype.names else ():
        if f"{reach} ".startswith(f"{text(a['River Name'])} {text(a['Reach Name'])} ") and "storage" in text(a["US Type"]).lower():
            return text(a["US Name"])
    return None


def _reservoir(r: Reader) -> None:
    f, c = r.f, r.c
    at = r.get("Geometry/Storage Areas/Attributes")
    if at is None or not len(at):
        c.reservoir["kind"] = "2d" if c.kind == "2d" else None
        return
    names = [text(a["Name"]) for a in at]
    holds = _above_the_reach(r, c.dam["name"]) if c.dam.get("where") == "inline" else c.dam.get("up")
    if holds not in names:  # ponds beside the river. The reservoir is in the cross sections above the dam, or in the mesh
        c.reservoir["kind"] = "2d" if c.kind == "2d" else "sections"
        return
    k = names.index(holds)
    info, v = r.get("Geometry/Storage Areas/Volume Elevation Info"), r.get("Geometry/Storage Areas/Volume Elevation Values")
    c.reservoir = {"kind": "storage area", "name": names[k]}
    if info is not None and v is not None and int(info[k][1]) > 1:
        q = v[int(info[k][0]):int(info[k][0]) + int(info[k][1])].astype(float)
        if text(np.asarray(f["Geometry/Storage Areas/Volume Elevation Values"].attrs.get("Column", ["Volume"])).ravel()[0]).lower().startswith("vol"):
            q = q[:, ::-1]
        c.reservoir["curve"] = (q * [r.ft, r.acft]).tolist()  # elevation, volume
    begin = r.get("Event Conditions/Unsteady/Initial Conditions/Storage Area Names")
    if begin is not None and names[k] in (at := [text(x) for x in begin]):  # the level it is given. In the time before the first output it can run down to another one
        c.reservoir["given_ft"] = float(f["Event Conditions/Unsteady/Initial Conditions/Storage Area Elevations"][at.index(names[k])]) * r.ft
    w = r.get(f"{SERIES}/Storage Areas/Water Surface")
    if w is not None:
        c.series["pool"] = w[:, k].astype(float) * r.ft
    g = f.get(f"{SERIES}/Storage Areas/{names[k]}/Storage Area Variables")
    if g is not None:
        i = {n: j for j, n in enumerate(_columns(g))}
        w = g[()].astype(float)
        for key, word, s in (("pool_in", "Total Inflow", r.cfs), ("pool_out", "Total Outflow", r.cfs), ("pool_volume", "Volume", r.acft)):
            if word in i:
                c.series[key] = w[:, i[word]] * s


# ---- 2D


class Mesh:
    def __init__(self, r: Reader, name: str):
        g = f"Geometry/2D Flow Areas/{name}"
        self.name, self.ft = name, r.ft
        self.at = r.get(f"{g}/Cells Center Coordinate").astype(float) * r.ft
        self.low = r.get(f"{g}/Cells Minimum Elevation").astype(float) * r.ft
        self.size = np.nan_to_num(r.get(f"{g}/Cells Surface Area").astype(float)) * r.ft**2
        self.fc = r.get(f"{g}/Faces Cell Indexes").astype(int)
        nv = r.get(f"{g}/Faces NormalUnitVector and Length").astype(float)
        self.length = nv[:, 2] * r.ft
        fp = r.get(f"{g}/Cells FacePoint Indexes")
        self.real = np.isfinite(self.low) & ((fp >= 0).sum(axis=1) > 2 if fp is not None else True)
        a, b = self.fc.T
        self.toward = np.where(((self.at[b] - self.at[a]) * nv[:, :2]).sum(axis=1) >= 0, 1.0, -1.0)
        self.inner = self.real[a] & self.real[b]
        self.rim = np.full(len(self.low), np.nan)  # the lowest ground along a cell's part of the mesh's edge
        z = r.get(f"{g}/Faces Minimum Elevation")
        if z is not None:
            for i, j in ((a, b), (b, a)):
                k = self.real[i] & ~self.real[j]
                np.fmin.at(self.rim, i[k], z[k].astype(float) * r.ft)
        info, v = r.get(f"{g}/Cells Volume Elevation Info"), r.get(f"{g}/Cells Volume Elevation Values")
        self.info, self.table = info, None if v is None else v.astype(float) * [r.ft, r.ft**3]
        info, v = r.get(f"{g}/Faces Area Elevation Info"), r.get(f"{g}/Faces Area Elevation Values")
        self.side_info, self.sides = info, None if info is None or v is None else v[:, :2].astype(float) * [r.ft, r.ft**2]
        n = r.get(f"{g}/Cells Center Manning's n")
        self.n = np.full(len(self.low), np.nan) if n is None else n.astype(float)
        self.cell_ft = float(np.sqrt(np.median(self.size[self.real & (self.size > 0)]))) if (self.real & (self.size > 0)).any() else float("nan")

    def area(self, k: int, z):
        """The flow area of one side of a cell with the water at z, square feet."""
        t = self.sides[int(self.side_info[k][0]):int(self.side_info[k][0]) + int(self.side_info[k][1])]
        return np.interp(z, t[:, 0], t[:, 1], left=0.0) + np.maximum(np.asarray(z) - t[-1, 0], 0.0) * self.length[k]

    def flow(self, speed, wse: np.ndarray) -> Optional[np.ndarray]:
        """The flow through every side, in the model's own units, of a plan that writes only the speed there: HEC-RAS takes the area at the higher of the two levels beside it. None where that would be too much
        to work out."""
        if self.sides is None or speed.size > MOST_SPEEDS:
            return None
        q = np.nan_to_num(speed[()].astype("float32"))
        for k in np.flatnonzero((q != 0).any(axis=0)):
            i, j = self.fc[k]
            if self.real[i] or self.real[j]:  # beside the mesh there is no water level
                q[:, k] *= self.area(k, np.fmax(wse[:, i] if self.real[i] else np.nan, wse[:, j] if self.real[j] else np.nan)) / self.ft**2
        return q

    def water(self, i: int, h: float) -> tuple[float, float]:
        """(cubic feet, wet square feet) in one cell with the water at h."""
        if not h > self.low[i] or self.info is None or self.table is None or int(self.info[i][1]) < 1:
            return 0.0, 0.0
        q = self.table[int(self.info[i][0]):int(self.info[i][0]) + int(self.info[i][1])]
        v = lambda z: float(np.interp(z, q[:, 0], q[:, 1]) + max(z - q[-1, 0], 0.0) * self.size[i])  # noqa: E731
        return v(h), float(np.clip((v(h) - v(max(h - 0.2, self.low[i]))) / max(min(0.2, h - self.low[i]), 1e-3), 0.0, self.size[i]))


def _areas(r: Reader) -> list[str]:
    """The 2D areas with results."""
    areas = r.f.get(f"{SERIES}/2D Flow Areas")
    return [k for k in (areas or {}) if hasattr(areas[k], "keys") and "Water Surface" in areas[k]]


def _river_leads(r: Reader, areas: list[str]) -> bool:
    """Whether the flood of a model with both runs down a river in 1D, with the 2D areas only above it or beside it, as behind a levee."""
    at, xs, reaches = r.get("Geometry/Cross Sections/Attributes"), r.f.get(f"{SERIES}/Cross Sections"), r.get("Geometry/River Centerlines/Attributes")
    if at is None or len(at) < 5 or xs is None or "Water Surface" not in xs or reaches is None or "DS Type" not in reaches.dtype.names or r.c.dam.get("down") in areas:
        return False
    if any(text(a["DS Type"]).startswith("2D") for a in reaches):
        return False  # it ends in one of them
    lines = r.get("Geometry/Boundary Condition Lines/Attributes")
    return r.c.dam.get("where") == "inline" or any(text(a["US Type"]).startswith("2D") for a in reaches) or lines is None or not len(lines)


def _left_out(r: Reader, way: Iterable[tuple[str, str]] = (), area: str = "") -> dict[str, list[str]]:
    """What else is in the run: the reaches and 2D areas that the flood is not followed through."""
    at, up = r.get("Geometry/Cross Sections/Attributes") if f"{SERIES}/Cross Sections" in r.f else None, r.c.dam.get("up")
    reaches = dict.fromkeys((text(a["River"]), text(a["Reach"])) for a in at) if at is not None else {}
    return {"reaches": [", ".join(k) for k in reaches if k not in way], "areas": [k for k in _areas(r) if k not in (area, up)]}


def _two(r: Reader) -> None:
    f, c = r.f, r.c
    areas, names = f.get(f"{SERIES}/2D Flow Areas"), _areas(r)
    if not names or _river_leads(r, names):
        return
    name = c.dam["down"] if c.dam.get("down") in names else max(names, key=lambda k: areas[k]["Water Surface"].shape[1])
    m = r.cells = Mesh(r, name)
    c.kind = "2d"
    a = areas[name]
    wse = a["Water Surface"][()].astype("float32") * r.ft
    top = f.get(f"{BASE}/Summary Output/2D Flow Areas/{name}/Maximum Water Surface")
    top = np.fmax(top[()][0].astype(float) * r.ft if top is not None else np.nanmax(wse, axis=0), m.low)
    q = a["Face Flow"][()].astype("float32") if "Face Flow" in a else m.flow(a["Face Velocity"], wse) if "Face Velocity" in a else None
    if q is not None:
        through_structures(inside(f, name), q, m.fc, m.toward)
        q *= r.cfs
    elif "Face Velocity" in a:
        c.gaps.append("two: the plan does not write the flow through the cell faces")
    wet = m.real & (top > m.low + WET_FT)
    deep = np.where(wet, top - m.low, 0.0)
    line = _path(r, m, q, top, name)
    _piled(c, m, wse, _at_breach(r, m, name), {x[2] for x in getattr(r, "above", [])})
    c.mesh |= {"area": name, "areas": len(names), "left_out": _left_out(r, area=name), "cells": int(m.real.sum()), "cell_ft": m.cell_ft, "smallest_cell_ft": float(np.sqrt(m.size[m.real].min())) if m.real.any() else None,
               "wet_cells": int(wet.sum()), "wet_acres": float(m.size[wet].sum() / 43560), "deepest_ft": float(deep.max()), "default_n": number(r.get("Geometry/2D Flow Areas/Attributes")[0]["Mann"]),
               "n_01": _pct(m.n[wet], 1), "n_10": _pct(m.n[wet], 10), "n_50": _pct(m.n[wet], 50), "n_90": _pct(m.n[wet], 90), "low_ft": float(np.nanmin(m.low[m.real])), "high_ft": float(np.nanmax(m.low[m.real]))}
    _edges(r, m, top, name)
    _shut(r, m, top, name)
    _speeds(r, m, name, wse)
    _hollows(r, m, wet)
    import shapely

    sta = shapely.line_locate_point(line, shapely.points(m.at))
    L, gap = line.length, max(line.length / PLACES, 2 * m.cell_ft)
    # places evenly down the path, a little inside its ends
    c.s = np.linspace(min(2 * m.cell_ft, 0.1 * L), max(L - 2 * m.cell_ft, 0.9 * L), PLACES)
    # the bank of a road or another step in the ground shows on the path itself, so its cells are kept too
    _down_the_valley(r, m, q, wse, top, wet, sta, line, gap)
    _weirs(r, line)
    _bridges(r, m, name, top, line)
    _squeezed(r, m, name, wse, q, line)


def _beside(r: Reader) -> None:
    """How the ground of the 2D area lies to the river that the stream map and the lidar show: geometry.beside."""
    m, reach = getattr(r, "cells", None), r.c.known.get("reach") or {}
    lies = geometry.beside(m.at[m.real], m.low[m.real], reach.get("river") or (), reach.get("sections") or ()) if m is not None else None
    if lies:
        r.c.mesh["beside"] = lies


# HEC-RAS lets less water over a weir once the water below it stands above its crest: the part of the free flow by the height below over the height above, the curve of its Hydraulic Reference Manual
# (figure 5-8, after Bradley). The plan's submergence exponent raises that part to a power
SUNK, PASSES = (0.0, 0.76, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 0.994, 1.0), (1.0, 1.0, 0.985, 0.96, 0.93, 0.88, 0.82, 0.72, 0.575, 0.40, 0.0)


def over_weir(above: float, below: float, sta: np.ndarray, z: np.ndarray, coef: float, exponent: float = 1.0) -> float:
    """The flow over a weir with this crest by HEC-RAS's own formula."""
    crest = (z[1:] + z[:-1]) / 2
    a, b = np.maximum(above - crest, 0.0), np.maximum(below - crest, 0.0)
    return float((coef * a**1.5 * np.interp(b / np.maximum(a, 1e-9), SUNK, PASSES) ** exponent * np.diff(sta)).sum())


def above_weir(q: float, below: float, sta: np.ndarray, z: np.ndarray, coef: float, exponent: float = 1.0) -> float:
    """The level above a weir at which so much flows over it, from the same formula."""
    lo = max(below, float(z.min()))
    hi = lo + 100.0
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if over_weir(m, below, sta, z, coef, exponent) < q else (lo, m)
    return hi


def _weirs(r: Reader, line) -> None:
    """The roads, levees and dams in a 2D area: where they stand, and for those that water runs over how high it stands over them at the largest flow, and how high it would stand by HEC's own
    curve for the same flow."""
    import shapely
    from shapely.geometry import LineString

    f, c, stand, found = r.f, r.c, [], []
    at, info, p = (r.get(f"Geometry/Structures/{k}") for k in ("Attributes", "Table Info", "Profile Data"))
    ci, cp, series = r.get("Geometry/Structures/Centerline Info"), r.get("Geometry/Structures/Centerline Points"), f.get(f"{SERIES}/SA 2D Area Conn")
    if any(x is None for x in (at, info, p, ci, cp, series)) or "Connection" not in at.dtype.names:
        return
    by_2d = "Use 2D for Overflow" if "Use 2D for Overflow" in at.dtype.names else None
    for i, a in enumerate(at):
        name, area = text(a["Connection"]), text(a["US SA/2D"])
        g = series.get(f"{area} {name}")
        if "ridge" in text(a["Mode"]) or not (text(a["US Type"]) == text(a["DS Type"]) == "2D") or area != text(a["DS SA/2D"]) or g is None or "Breaching Variables" in g:
            continue
        first, many = int(ci[i][0]), int(ci[i][1])
        if many < 2:
            continue
        meets = shapely.shortest_line(line, LineString(cp[first:first + many].astype(float) * r.ft))
        here = {"name": name, "s_ft": float(shapely.line_locate_point(line, shapely.Point(meets.coords[0]))), "off_ft": float(meets.length)}
        stand.append(here)
        v, k, n = g.get("Structure Variables"), int(info[i]["Centerline Profile (Index)"]), int(info[i]["Centerline Profile (Count)"])
        if v is None or n < 2:
            continue
        cols, x = _columns(v), np.nan_to_num(v[()].astype(float))
        if not {"Stage HW", "Stage TW"} <= set(cols):
            continue
        q = x[:, cols.index("Weir Flow" if "Weir Flow" in cols else "Total Flow")] * r.cfs
        t = int(np.abs(q).argmax())
        near = slice(max(t - 1, 0), t + 2)  # the flow over a drowned weir can jump for a moment
        q, hw, tw = abs(float(np.median(q[near]))), *(float(np.median(x[near, cols.index(w)])) * r.ft for w in ("Stage HW", "Stage TW"))
        hw, tw = max(hw, tw), min(hw, tw)  # water can also run back over a road
        prof = p[k:k + n].astype(float) * r.ft
        sta = np.linspace(prof[0, 0], prof[-1, 0], max(4 * n, 400))
        z, coef = np.interp(sta, *prof.T), float(a["Weir Coef"]) * (r.ft**0.5 if r.si else 1.0)
        over = hw - float(z.min())
        if q < 50.0 or over < 1.0 or not coef > 0:
            continue
        n_ = float(c.plan.get("submergence") or 1.0)
        found.append({**here, "by_2d": bool(by_2d and int(a[by_2d])), "exponent": n_, "opening": _is_opening(sta, z),
                      "flow_cfs": q, "over_ft": over, "share": max(tw - float(z.min()), 0.0) / over, "formula_ft": above_weir(q, tw, sta, z, coef, n_) - float(z.min()),
                      "free_ft": above_weir(q, tw, sta, z, coef) - float(z.min())})
    c.mesh["structures"], c.mesh["weirs"] = stand, found


def _is_opening(sta: np.ndarray, z: np.ndarray, wall: float = 3.0, within: float = 15.0) -> bool:
    """Whether the lowest place of a crest is the bottom of an opening through the bank: on both sides it goes up by 3 ft or more within 15 ft, before it is as high as most of the crest. Where a road only dips, it
    rises over a long way."""
    low, usual, ahead = int(z.argmin()), float(np.median(z)), max(int(round(within / (sta[1] - sta[0]))), 1)

    def steep(side: np.ndarray) -> bool:  # from the lowest place outwards
        side = side[: int((side >= usual).argmax()) + 1] if (side >= usual).any() else side
        return float((side[np.minimum(np.arange(len(side)) + ahead, len(side) - 1)] - side).max()) >= wall

    return steep(z[low::-1]) and steep(z[low:])


def _bridges(r: Reader, m: Mesh, name: str, top: np.ndarray, line) -> None:
    """The bridges inside the 2D area that the flood reaches, each with the room under its deck, by its own sections and by the ground of the mesh. The sections only say how much the bridge holds the water back. What
    flows goes through the sides of the cells below it, and those stand on the terrain. Where the terrain has the road's fill in the opening, next to nothing gets through."""
    import shapely

    at, info, p, ci, cp = (r.get(f"Geometry/Structures/{k}") for k in ("Attributes", "Table Info", "Profile Data", "Centerline Info", "Centerline Points"))
    points, ends = (r.get(f"Geometry/2D Flow Areas/{name}/{k}") for k in ("FacePoints Coordinate", "Faces FacePoint Indexes"))
    if any(x is None for x in (at, info, p, ci, cp, points, ends)) or m.sides is None or "US BR Lid Profile (Count)" not in info.dtype.names or "Connection" not in at.dtype.names:
        return
    points, long, found = points.astype(float) * r.ft, m.length[m.inner], []
    for a, t, (first, many) in zip(at, info, ci[:, :2].astype(int)):
        if text(a["Type"]) != "Connection" or not text(a["US SA/2D"]) == text(a["DS SA/2D"]) == name or many < 2 or not len(long) or any(int(t[f"{k} Profile (Count)"]) < 2 for k in ("US BR", "DS BR", "US BR Lid", "DS BR Lid")):
            continue
        way = shapely.LineString(cp[first:first + many].astype(float) * r.ft)
        x, u = np.arange(0.5, way.length, 1.0), [shapely.points(points[ends[:, i]]) for i in (0, 1)]
        profile = lambda k: np.interp(x, *(p[int(t[f"{k} Profile (Index)"]):][:int(t[f"{k} Profile (Count)"])].astype(float) * r.ft).T)  # noqa: E731
        bed, deck = np.maximum(profile("US BR"), profile("DS BR")), np.minimum(profile("US BR Lid"), profile("DS BR Lid"))
        on = np.flatnonzero(np.maximum(*(shapely.distance(way, q) for q in u)) < 0.05 * np.median(long))
        room = free = 0.0
        low, wet = np.inf, -np.inf
        for k in on:
            lo, hi = sorted(float(shapely.line_locate_point(way, q[k])) for q in u)
            under = (x >= lo) & (x < hi) & (deck - bed > 0.5)
            if under.any():
                own = float((deck - bed)[under].sum())
                room, free = room + own, free + min(own, float(m.area(k, float(deck[under].mean()))))
                low, wet = min(low, float(m.sides[int(m.side_info[k][0]), 0])), max(wet, float(np.nanmax(top[m.fc[k]])))
        if room > 0 and wet > float(bed[deck - bed > 0.5].min()) + 1.0:
            meets = shapely.shortest_line(line, way)
            found.append({"name": text(a["Connection"]), "s_ft": float(shapely.line_locate_point(line, shapely.Point(meets.coords[0]))), "off_ft": float(meets.length), "room_ft2": room, "free_ft2": free,
                          "bed_ft": float(bed[deck - bed > 0.5].min()), "low_ft": low})
    if found:
        r.c.mesh["bridges"] = found


MOST_SPEEDS = 4e8  # speeds at cell sides and moments that are still worked through
FAST_FPS, STEP_DOWN_FT, TIGHT, TIGHT_PART = 5.0, 1.0, 1.2, 0.05  # slower water and lower steps have no need to be looked at; so many times what fits; this part of the largest flow through any side
TWO_G = 2 * 32.174


def _squeezed(r: Reader, m: Mesh, name: str, wse: np.ndarray, q: Optional[np.ndarray], line) -> None:
    """Sides of cells that more water goes through than fits. No opening passes more than critical flow at the energy that the water brings along: the level above and the speed that it arrives with. HEC-RAS's
    2D equations take the whole drop at a narrow place across one row of cell sides, as if next to nothing had to be spent on speeding the water up, and then the water above stands too low. The sides under
    a road or a dam that is a structure of the model are left out, the cells that such a structure lets its water into, and those around the breach."""
    import shapely

    c, area, fast = r.c, m.area, r.get(f"{BASE}/Summary Output/2D Flow Areas/{name}/Maximum Face Velocity")
    if m.sides is None or fast is None or q is None:
        return
    bed = lambda k: float(m.sides[int(m.side_info[k][0]), 0])  # noqa: E731

    def fits(k: int, energy: float, below: float) -> float:
        z = np.linspace(min(max(below, bed(k)), energy), energy, 60)
        return float((area(k, z) * np.sqrt(TWO_G * (energy - z))).max())

    i, j = m.fc.T
    quick = m.inner & (np.abs(np.nan_to_num(fast[0].astype(float))) * r.ft > FAST_FPS)
    near = set(_at_breach(r, m, name))
    for _ in range(2 if near else 0):  # around the breach the water stands as HEC-RAS piles it up: _piled
        near |= set(j[np.isin(i, list(near))].tolist()) | set(i[np.isin(j, list(near))].tolist())
    if c.dam.get("down") in (None, name):
        near |= {x[2] for x in getattr(r, "below", [])}
    conns = inside(r.f, name)
    near |= {x[2] for n in conns if hasattr(conns[n], "keys") for x in _cells_along(conns[n], r.ft, "Tailwater Cells")}  # water comes into them out of a structure, with a speed that the cell knows nothing of
    quick &= ~(np.isin(i, list(near)) | np.isin(j, list(near)))
    k = np.flatnonzero(quick)
    ways = [shapely.LineString(x) for x in _structure_lines(r)]
    if ways and len(k):
        half = shapely.points((m.at[i[k]] + m.at[j[k]]) / 2)
        k = k[np.min([shapely.distance(w, half) for w in ways], axis=0) > 0.25 * m.cell_ft]
    if not len(k):
        return
    most = np.abs(q[:, k]).max(axis=0)
    beside: dict[int, list[int]] = {}
    for f in np.flatnonzero(m.inner):
        beside.setdefault(int(i[f]), []).append(int(f))
        beside.setdefault(int(j[f]), []).append(int(f))
    found = []
    for f, peak in zip(k[most > TIGHT_PART * most.max()], most[most > TIGHT_PART * most.max()]):
        t = int(np.abs(q[:, f]).argmax())
        up, dn = (i[f], j[f]) if q[t, f] * m.toward[f] > 0 else (j[f], i[f])
        high, low = float(wse[t, up]), float(wse[t, dn])
        if high - low < STEP_DOWN_FT:
            continue
        room = m.water(up, high)[0] / math.sqrt(m.size[up])
        energy = high + min((peak / max(room, 1e-6)) ** 2 / TWO_G, 30.0)
        into = [(abs(q[t, b]), area(b, max(wse[t, i[b]], wse[t, j[b]]))) for b in beside[int(up)] if b != f and q[t, b] * m.toward[b] * (1.0 if j[b] == up else -1.0) > 0]  # the water that comes in through the cell's other sides
        if into:
            energy = max(energy, high + sum(a * min((a / max(b, 1e-6)) ** 2 / TWO_G, 60.0) for a, b in into) / sum(a for a, _ in into))
        most_, now = fits(f, energy, -np.inf), fits(f, energy, low)
        if peak < TIGHT * now:
            continue
        a, b = energy, energy + 1.0
        while fits(f, b, low) < peak and b < energy + 200.0:
            b = energy + 2 * (b - energy)
        for _ in range(20):
            x = (a + b) / 2
            a, b = (a, x) if fits(f, x, low) >= peak else (x, b)
        found.append({"xy": ((m.at[up] + m.at[dn]) / 2 / r.ft).round(1).tolist(), "flow_cfs": float(peak), "fits_cfs": now, "most_cfs": most_, "higher_ft": b - energy, "above_ft": high, "below_ft": low, "energy_ft": energy, "bottom_ft": bed(f),
                      "wide_ft": float(area(f, high) - area(f, high - 0.5)) / 0.5, "hr": float(c.t[t]), "cell_ft": float(math.sqrt(m.size[up]))})
    kept: list[dict] = []
    for x in sorted(found, key=lambda x: -x["flow_cfs"] * x["higher_ft"]):
        first = next((y for y in kept if math.dist(x["xy"], y["xy"]) * r.ft < 4 * m.cell_ft), None)
        if first is None:
            s = float(shapely.line_locate_point(line, shapely.Point(np.array(x["xy"]) * r.ft)))
            passes = float(np.nan_to_num(np.abs(c.flow[:, int(np.argmin(np.abs(c.s - s)))])).max()) if c.flow is not None and np.size(c.flow) else 0.0
            kept.append(x | {"s_ft": s, "sides": 1, "place_cfs": passes})
        else:  # another side of the same opening
            for n in ("flow_cfs", "fits_cfs", "most_cfs", "wide_ft"):
                first[n] += x[n]
            first["sides"] += 1
    c.mesh["squeezes"] = kept[:6]


def _structure_lines(r: Reader) -> list[np.ndarray]:
    """The lines of all structures of the model, in feet."""
    info, p = r.get("Geometry/Structures/Centerline Info"), r.get("Geometry/Structures/Centerline Points")
    return [] if info is None or p is None else [p[int(a[0]):int(a[0]) + int(a[1])].astype(float) * r.ft for a in info if int(a[1]) > 1]


def _in_front(r: Reader, m: Mesh, lows: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """Which hollows lie at the foot of a road, levee or dam of the model that stands higher than their rim: the pond above a bank whose opening is closed, and no hole in the terrain. lows: the lowest cell of each hollow."""
    import shapely

    out = np.zeros(len(lows), bool)
    at, info, p, ci, cp = (r.get(f"Geometry/Structures/{k}") for k in ("Attributes", "Table Info", "Profile Data", "Centerline Info", "Centerline Points"))
    if any(x is None for x in (at, info, p, ci, cp)):
        return out
    places, ground = shapely.points(m.at[lows]), m.low[lows]
    for i in range(len(at)):
        (k, n), (j, l) = (int(info[i][f"Centerline Profile ({q})"]) for q in ("Index", "Count")), (int(q) for q in ci[i][:2])
        if n < 2 or l < 2:
            continue
        way, top = shapely.LineString(cp[j:j + l].astype(float) * r.ft), p[k:k + n].astype(float) * r.ft
        crest = np.interp(shapely.line_locate_point(way, places), *top.T)
        out |= (crest > rim - 0.5) & (shapely.distance(way, places) < 1.5 * np.sqrt(m.size[lows]) + BANK_FOOT * (crest - ground))
    return out


def _hollows(r: Reader, m: Mesh, wet: np.ndarray) -> None:
    """Ground that water can only leave by rising first. Wide hollows lie behind road banks; small deep ones are holes in the terrain data, where no bank of the model stands beside them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

    a, b = m.fc[m.inner].T
    n, low = len(m.at), np.where(m.real, m.low, np.inf)
    side = np.zeros(n, bool)
    for p, q in (m.fc.T, m.fc.T[::-1]):
        side[p[~m.real[q]]] = True
    side &= m.real
    up = np.maximum(low[a], low[b])
    base = float(low[m.real].min()) - 1.0
    e = np.flatnonzero(side)  # water can leave everywhere along the edge of the mesh: only hollows inside it count
    g = coo_matrix((np.r_[up, low[e]] - base, (np.r_[a, np.full(len(e), n)], np.r_[b, e])), shape=(n + 1, n + 1))
    tree = minimum_spanning_tree(g.tocsr())
    order, before = breadth_first_order(tree, n, directed=False)
    fill = np.append(low, -np.inf)
    for i in order[1:]:
        fill[i] = max(fill[before[i]], low[i])
    deep = np.where(np.isfinite(low), fill[:n] - np.where(np.isfinite(low), low, 0.0), 0.0)
    hole = deep > 3.0
    stats = {"hollows": 0, "small_hollows": 0, "small_hollow_ft": 0.0, "wide_hollow_ft": 0.0, "hollow_acres": float(m.size[hole].sum() / 43560)}
    if hole.any():
        k = hole[a] & hole[b]
        _, part = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(n, n)), directed=False)
        ids, back = np.unique(part[hole], return_inverse=True)
        depth, count = np.zeros(len(ids)), np.bincount(back)
        np.maximum.at(depth, back, deep[hole])
        small = count <= 9
        lows = np.flatnonzero(hole)[np.lexsort((-deep[hole], back))]  # the lowest cell of each hollow
        lows = lows[np.unique(back[np.lexsort((-deep[hole], back))], return_index=True)[1]]
        stats["hollow_at"] = _spread(m, lows, depth, r.ft)
        stats["wide_hollow_ft"] = float(depth[~small].max()) if (~small).any() else 0.0
        small &= wet[lows]  # a hole that the flood never reaches changes nothing
        small &= ~_in_front(r, m, lows, fill[lows])
        stats.update(hollows=int(len(ids)), small_hollows=int((small & (depth > 8)).sum()))
        if small.any():
            i = int(np.where(small, depth, -1.0).argmax())
            stats["small_hollow_ft"], stats["small_hollow_xy"] = float(depth[i]), (m.at[lows[i]] / r.ft).round(1).tolist()
    high = np.full(n, -np.inf)  # and ground that stands alone above everything around it
    np.maximum.at(high, a, low[b])
    np.maximum.at(high, b, low[a])
    alone = np.where(m.real & ~side, low - high, -np.inf)  # at the edge of the mesh most of the ground around a cell is not there to compare with
    alone = np.where(np.isfinite(alone), alone, 0.0)
    stats["spike_ft"] = float(max(alone.max(), 0.0)) if len(alone) else 0.0
    if stats["spike_ft"] > 0:
        stats["spike_xy"] = (m.at[int(alone.argmax())] / r.ft).round(1).tolist()
    r.c.mesh.update(stats)


def _pct(x: np.ndarray, p: float) -> Optional[float]:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else None


def _at_breach(r: Reader, m: Mesh, area: str) -> list[int]:
    """The lowest ground of the cells that the breach opens onto, and the lowest beside the whole dam with its place along the dam. Gives those cells."""
    import shapely

    d, ln = r.c.dam, getattr(r, "line", None)
    at, wide = d.get("breach_center_ft"), max((d.get("set") or {}).get("width_ft") or d.get("bottom_width_ft") or 0.0, 0.0)
    if at is None:
        return []
    named = [x for x in getattr(r, "below", []) if x[2] < len(m.low)] if d.get("down") in (None, area) else []
    here = [x for x in named if x[0] < at + 0.5 * max(wide, 1.0) and x[1] > at - 0.5 * max(wide, 1.0)]
    if here:
        a, b, i = min(named, key=lambda x: m.low[x[2]])
        d.update(breach_ground_ft=float(min(m.low[x[2]] for x in here)), least_ground_ft=float(m.low[i]), least_ground_at_ft=0.5 * (a + b))
        return sorted({x[2] for x in here})
    if ln is None or len(ln) < 2:
        return []
    line, p = shapely.LineString(ln * r.ft), shapely.points(m.at)
    a, b = m.fc.T
    k = np.unique(np.r_[a[~m.real[b]], b[~m.real[a]]])  # the cells on the edge of the mesh, which can begin some way below the dam's middle
    far, sta = shapely.distance(line, p[k]), shapely.line_locate_point(line, p[k])
    ok = m.real[k] & (sta > 0) & (sta < line.length)
    here = ok & (np.abs(sta - at) <= 0.5 * wide + 0.75 * m.cell_ft)
    if not here.any():
        return []
    here &= far < far[here].min() + m.cell_ft
    ok &= far < far[here].max() + m.cell_ft
    i = int(np.where(ok, m.low[k], np.inf).argmin())
    d.update(breach_ground_ft=float(m.low[k][here].min()), least_ground_ft=float(m.low[k][i]), least_ground_at_ft=float(sta[i]))
    return [int(i) for i in k[here]]


def _piled(c: Case, m: Mesh, wse: np.ndarray, cells: list[int], above: Collection[int] = ()) -> None:
    """The water around the cells that the breach pours into, while it lets out the most, and the length of the edge over which it leaves them. HEC-RAS holds the breach back for the water in those cells, where
    the flow comes to rest and piles up. above: the cells on the other side of a dam that stands inside the mesh."""
    q = c.series.get("dam_flow")
    if not cells or q is None or len(q) != len(wse) or c.dam.get("breach_hr") is None:
        return
    i = int(np.argmax(np.where(c.t >= c.dam["breach_hr"], q, -np.inf)))
    a, b = m.fc[m.inner].T
    seen = {k for k in cells if m.real[k]}
    around: set[int] = set()
    for _ in range(2):  # the cells beside them, and those beside these
        ring = (set(b[np.isin(a, list(seen))].tolist()) | set(a[np.isin(b, list(seen))].tolist())) - set(above)
        around |= ring - seen
        seen |= ring
    k = np.array([j for j in around - set(cells) if wse[i, j] > m.low[j] + 0.5], int)  # not those that the flood hardly touches, further up the hillside
    if len(k):
        mine, other = [*cells], [*cells, *above]
        out = np.isin(a, mine) & ~np.isin(b, other) | np.isin(b, mine) & ~np.isin(a, other)
        c.dam.update(around_ft=float(np.median(wse[i, k])), around_hr=float(c.t[i]), breach_edge_ft=float(m.length[m.inner][out].sum()))


def _path(r: Reader, m: Mesh, q: Optional[np.ndarray], top: np.ndarray, name: str):
    """The way most of the water takes from the dam to the downstream end, as a smooth line."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from shapely.geometry import LineString

    c = r.c
    a, b = m.fc[m.inner].T
    strong = np.abs(q[:, m.inner]).max(axis=0).astype(float) if q is not None else np.clip(np.minimum(top[a], top[b]) - np.maximum(m.low[a], m.low[b]), 0, None) ** 1.67
    if not strong.max() > 0:
        raise ValueError("no water moves in the 2D area")
    d = np.hypot(*(m.at[a] - m.at[b]).T)
    w = d / (strong / strong.max() + 1e-4)
    n = len(m.at)
    graph = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    # start: at the breach on the dam's line, else where the most water comes out of the dam
    idx = np.flatnonzero(m.real)
    start = None
    ln = getattr(r, "line", None)
    if ln is not None and len(ln) > 1:
        ln = LineString(ln * r.ft)
        at = c.dam.get("breach_center_ft")
        p = ln.interpolate(at if at is not None else ln.length / 2)
        near = idx[np.hypot(*(m.at[idx] - [p.x, p.y]).T).argsort()[:12]]
        start = int(near[np.argmin(m.low[near] + 0.002 * np.hypot(*(m.at[near] - [p.x, p.y]).T))])
    if start is None:
        start = int(a[strong.argmax()])
    dist, prev = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    ends = _outlet_cells(r, m, name)
    ends = [i for i in ends if np.isfinite(dist[i])]
    if ends:
        end = min(ends, key=lambda i: m.low[i] - 0.001 * (top[i] - m.low[i]))
    else:
        way = np.where(np.isfinite(dist) & (top > m.low + WET_FT), np.hypot(*(m.at - m.at[start]).T), -1.0)
        end = int(way.argmax())
    way, k = [], int(end)
    while k >= 0 and k != start and len(way) < n:
        way.append(k)
        k = int(prev[k])
    way.append(start)
    p = m.at[way[::-1]]
    if len(p) < 4:
        raise ValueError("the water's path is too short to measure")
    if len(p) > 6:  # cell centers zigzag: average over five
        pad = np.vstack([p[[0, 0]], p, p[[-1, -1]]])
        p = np.vstack([p[:1], np.stack([np.convolve(pad[:, j], np.ones(5) / 5, "valid") for j in (0, 1)], axis=1)[1:-1], p[-1:]])
    g = shapely.simplify(LineString(p), 0.25 * m.cell_ft)
    xy = np.array(g.coords)
    c.mesh["path"], c.mesh["path_at"] = (xy / r.ft).round(1).tolist(), np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy[:, :2], axis=0).T))].round(1).tolist()
    c.mesh["path_ft"] = float(g.length)
    r.way = np.array(way[::-1])
    return g


def _outlet_cells(r: Reader, m: Mesh, name: str) -> list[int]:
    """The cells along the line where water leaves the model: the line with the largest outflow."""
    f = r.f
    g = f.get(f"{SERIES}/2D Flow Areas/{name}/Boundary Conditions") or f.get(f"{SERIES}/Boundary Conditions")
    at, faces = r.get("Geometry/Boundary Condition Lines/Attributes"), r.get("Geometry/Boundary Condition Lines/External Faces")
    if g is None or at is None or faces is None:
        return []
    out = {}
    for k in g:
        x = g[k]
        if " - " in k or not hasattr(x, "shape") or x.ndim != 2 or x.shape[1] < 2:
            continue
        flow = x[()][:, 1].astype(float)
        out[k.strip()] = float(np.nansum(flow))
    types = {text(a["Name"]): text(a["Type"]) for a in at}
    kinds = _kinds(r)
    lines = [k for k in out if kinds.get(k) != "flow hydrograph"] or list(out)
    if not lines:
        return []
    want = max(lines, key=lambda k: abs(out[k]))
    r.outlet = want
    r.c.ends["outlet"] = {"name": want, "kind": kinds.get(want), "type": types.get(want)}
    ids = [i for i, a in enumerate(at) if text(a["Name"]) == want]
    r.last = np.unique([int(x["Face Index"]) for x in faces if int(x["BC Line ID"]) in ids]).astype(int)
    cells = m.fc[r.last].ravel()
    return sorted(set(cells[m.real[cells]].tolist()))


def _kinds(r: Reader) -> dict[str, str]:
    """{boundary line: what drives it}."""
    out = {}
    g = r.f.get("Event Conditions/Unsteady/Boundary Conditions")
    for kind in g or {}:
        for k in g[kind]:
            name = k.split("BCLine:")[-1].strip() if "BCLine:" in k else k.strip()
            out[name] = {"Flow Hydrographs": "flow hydrograph", "Normal Depths": "normal depth", "Stage Hydrographs": "stage hydrograph", "Rating Curves": "rating curve"}.get(kind, kind.lower())
    return out


def _neighbors(r: Reader, area: str) -> list[np.ndarray]:
    """The lines of the structures that tie a 2D area to a 1D river, a storage area or another 2D area, the dam left out. Water comes in and goes out there too, for example over a levee."""
    at, info, pts = r.get("Geometry/Structures/Attributes"), r.get("Geometry/Structures/Centerline Info"), r.get("Geometry/Structures/Centerline Points")
    if at is None or info is None or pts is None or "US SA/2D" not in at.dtype.names:
        return []
    own, out = r.c.dam.get("name"), []
    for a, i in zip(at, info):
        two = {text(a["US SA/2D"]), text(a["DS SA/2D"])}
        if area in two and len(two) == 2 and own not in (text(a["Connection"]), text(a["Groupname"])) and int(i[1]) > 1:
            out.append(pts[int(i[0]):int(i[0]) + int(i[1])] * r.ft)
    return out


def _shut(r: Reader, m: Mesh, top: np.ndarray, name: str) -> None:
    """Where a given water level is to let the water out, like the sea's, but the ground at the edge of the mesh stands higher. HEC-RAS takes the room for the water there from that level alone:
    nothing leaves over such ground, however deep the flood stands on it."""
    lines, faces, z = r.get("Geometry/Boundary Condition Lines/Attributes"), r.get("Geometry/Boundary Condition Lines/External Faces"), r.get(f"Geometry/2D Flow Areas/{name}/Faces Minimum Elevation")
    g = r.f.get(f"{SERIES}/2D Flow Areas/{name}/Boundary Conditions") or r.f.get(f"{SERIES}/Boundary Conditions")
    if any(x is None for x in (lines, faces, z, g)):
        return
    given, kinds, found = {k.strip(): g[k] for k in g}, _kinds(r), []
    for i, a in enumerate(lines):
        line = text(a["Name"])
        if kinds.get(line) != "stage hydrograph" or getattr(given.get(line), "ndim", 0) != 2 or "SA-2D" in lines.dtype.names and text(a["SA-2D"]) not in (name, ""):
            continue
        level, k = float(np.nanmax(given[line][()][:, 0])) * r.ft, np.unique([int(x["Face Index"]) for x in faces if int(x["BC Line ID"]) == i])
        if not len(k) or k[-1] >= len(m.fc):
            continue
        ground, cell = z[k].astype(float) * r.ft, np.where(m.real[m.fc[k, 0]], m.fc[k, 0], m.fc[k, 1])
        deep = np.maximum(top[cell] - ground, 0.0)
        carries, over, under = m.length[k] * deep ** (5 / 3), ground >= level, deep > WET_FT
        if carries[over].sum() > 0:
            found.append({"line": line, "level_ft": level, "share": float(carries[over].sum() / carries.sum()), "shut_ft": float(m.length[k][over & under].sum()), "of_ft": float(m.length[k][under].sum()),
                          "deep_ft": float((carries * deep)[over].sum() / carries[over].sum()), "ground_ft": float((carries * ground)[over].sum() / carries[over].sum())})
    if found:
        r.c.ends["shut"] = max(found, key=lambda x: x["share"] * x["deep_ft"])


def _edges(r: Reader, m: Mesh, top: np.ndarray, name: str) -> None:
    """Water standing against the end of the mesh, away from the dam and the lines where water comes in or goes out."""
    import shapely
    from shapely.geometry import LineString

    a, b = m.fc.T
    side = np.zeros(len(m.at), bool)
    side[a[~m.real[b]]] = True
    side[b[~m.real[a]]] = True
    side &= m.real
    skip = []
    info, pts = r.get("Geometry/Boundary Condition Lines/Polyline Info"), r.get("Geometry/Boundary Condition Lines/Polyline Points")
    if info is not None and pts is not None:
        skip += [LineString(pts[int(i[0]):int(i[0]) + int(i[1])] * r.ft).buffer(4 * m.cell_ft) for i in info if int(i[1]) > 1]
    ln = getattr(r, "line", None)
    if ln is not None and len(ln) > 1:
        skip.append(LineString(ln * r.ft).buffer(6 * m.cell_ft))
    ties = _neighbors(r, name)
    if ties:
        r.c.mesh["tied"] = len(ties)
        info, pts = r.get("Geometry/River Edge Lines/Polyline Info"), r.get("Geometry/River Edge Lines/Polyline Points")  # the ends of the cross sections: along them the river goes on in 1D
        if info is not None and pts is not None:
            ties = ties + [pts[int(i[0]):int(i[0]) + int(i[1])] * r.ft for i in info if int(i[1]) > 1]
        skip += [LineString(x).buffer(6 * m.cell_ft) for x in ties]
    e = np.flatnonzero(side)
    if skip:
        e = e[~shapely.contains_xy(shapely.unary_union(skip), m.at[e, 0], m.at[e, 1])]
    deep = top[e] - np.fmax(m.low[e], m.rim[e])  # a large cell can hold a river and the hillside beside it: there the water ends at the hill and not at the mesh
    r.c.mesh.update(edge_cells=int(len(e)), edge_wet=int((deep > 0.5).sum()), edge_deepest_ft=float(deep.max()) if len(e) else 0.0, edge_mean_wet_ft=float(deep[deep > 0.5].mean()) if (deep > 0.5).any() else 0.0)
    r.c.mesh["edge_at"] = _spread(m, e[deep > 0.5], deep[deep > 0.5], r.ft)


def _spread(m: Mesh, cells: np.ndarray, size: np.ndarray, ft: float, n: int = 6) -> list[list[float]]:
    """The worst few of some cells, not all from one spot: [x, y, feet] in the model's own coordinates."""
    out: list[int] = []
    for j in np.argsort(-size):
        if all(np.hypot(*(m.at[cells[j]] - m.at[cells[i]])) > 8 * m.cell_ft for i in out):
            out.append(int(j))
        if len(out) == n:
            break
    return [[round(float(m.at[cells[j]][0] / ft), 1), round(float(m.at[cells[j]][1] / ft), 1), round(float(size[j]), 1)] for j in out]


def _least_step(r: Reader, name: str) -> Optional[float]:
    """The shortest step in seconds that a 2D run took. HEC-RAS 6.6 writes the step down at every output. 6.2 does not, and there the solver's clock says it, one time in days for every step. Without either it is the plan's interval."""
    dt = r.get(f"{SERIES}/2D Flow Areas/{name}/Computations/Time Step")
    if dt is None and (t := r.get("Results/Unsteady/Output/Output Blocks/Computation Block/Global/Time")) is not None:
        dt = 86400 * np.diff(t.astype(float).ravel())
    dt = np.zeros(0) if dt is None else dt[np.isfinite(dt) & (dt > 0.001)]
    return round(float(dt.min()), 3) if dt.size else r.c.plan.get("step_s")


def _speeds(r: Reader, m: Mesh, name: str, wse: np.ndarray) -> None:
    v = r.get(f"{BASE}/Summary Output/2D Flow Areas/{name}/Maximum Face Velocity")
    if v is None:
        return
    v = np.abs(v[0].astype(float)) * r.ft
    a, b = m.fc[m.inner].T
    v = v[m.inner]
    ok = np.isfinite(v) & (v > 0.01)
    if ok.any():
        d = np.hypot(*(m.at[a] - m.at[b]).T)
        r.c.mesh.update(fastest_fps=float(v[ok].max()), fast_99_fps=float(np.percentile(v[ok], 99)), fast_50_fps=float(np.percentile(v[ok], 50)))
        step = _least_step(r, name)
        if step:
            r.c.mesh.update(courant_99=float(np.percentile(v[ok] * step / d[ok], 99)), courant_max=float((v[ok] * step / d[ok]).max()), least_step_s=float(step))
    x = r.get(f"{SERIES}/2D Flow Areas/{name}/Computations/Max Face Velocity")
    if x is not None:
        r.c.series["fastest"] = np.nan_to_num(x[:, 0].astype(float)) * r.ft


def _down_the_valley(r: Reader, m: Mesh, q, wse, top, wet, sta, line, gap: float) -> None:
    c = r.c
    n = len(c.s)
    if q is not None:
        cuts, run = Cuts(Cells(m.at, m.low, m.fc, m.toward, m.real), np.array(line.coords), getattr(r, "last", ())), SimpleNamespace(top=top, face_flow=q)
        c.flow = np.column_stack([cuts.flow(run, s) for s in c.s])
    c.level = np.zeros((len(c.t), n))
    x = {k: np.full(n, np.nan) for k in ("bed", "top", "area", "width", "n", "q_peak", "t_peak", "t_top")}
    way_sta, held = sta[r.way], []
    for k, s in enumerate(c.s):
        i = int(r.way[np.argmin(np.abs(way_sta - s))])
        near = np.flatnonzero(m.real & (np.hypot(*(m.at - m.at[i]).T) < 2.1 * m.cell_ft))
        j = int(near[np.argmin(m.low[near])]) if len(near) else i
        h = np.fmax(wse[:, j].astype(float), m.low[j])
        c.level[:, k] = h
        x["bed"][k], x["top"][k], x["t_top"][k] = m.low[j], max(top[j], m.low[j]), c.t[int(h.argmax())]
        if q is not None:
            p = int(c.flow[:, k].argmax())
            x["q_peak"][k], x["t_peak"][k] = c.flow[p, k], c.t[p]
            part = np.clip((gap / 2 + m.cell_ft / 2 - np.abs(sta - s)) / m.cell_ft, 0.0, 1.0)  # how much of each cell lies in this stretch
            near = np.flatnonzero(wet & (part > 0))
            v = np.array([m.water(int(u), float(wse[p, u])) for u in near]).reshape(-1, 2) * part[near, None]
            if len(v):
                x["area"][k], x["width"][k] = v[:, 0].sum() / gap, v[:, 1].sum() / gap
                w = v[:, 0]
                nn = m.n[near]
                ok = np.isfinite(nn) & (w > 0)
                x["n"][k] = float((nn[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
                held.append((nn[ok], w[ok]))
    c.along = x
    c.mesh["n_held"] = shares(*map(np.concatenate, zip(*held))) if held else []
    given = m.real & np.isfinite(m.n)
    c.mesh["n_area"] = shares(m.n[given], m.size[given], 40)
    # the ground and the highest water along the path cell by cell: steps in them are road banks or walls
    z, h = m.low[r.way], np.fmax(top[r.way], m.low[r.way])
    k = np.linspace(0, len(z) - 1, min(len(z), 160)).astype(int)
    c.along["path_s"], c.along["path_bed"], c.along["path_top"] = way_sta[k], z[k], h[k]


def shares(value: np.ndarray, weight: np.ndarray, most: int = 24) -> list[list[float]]:
    """The values that carry the most weight, each with its share of all of it, the heaviest first."""
    v, i = np.unique(np.round(value, 5), return_inverse=True)
    w = np.bincount(i.ravel(), weight, len(v))
    return [[float(v[k]), round(float(w[k] / w.sum()), 4)] for k in np.argsort(-w)[:most]] if w.sum() > 0 else []


# ---- 1D


@dataclass
class Way:
    """The way of the flood through a 1D model."""

    reaches: dict[tuple[str, str], float]  # the reaches it runs through one after the other, each with what is added to its river stations so that the numbers fall all the way down
    sections: list[tuple[str, str, str]]  # river, reach and river station of each cross section
    rs: np.ndarray  # their river stations as such numbers
    s: np.ndarray  # feet from the first one

    def at(self, river: str, reach: str, rs: Any) -> Optional[float]:
        """A river station of the model as such a number."""
        x = station(rs)
        return None if x is None or (river, reach) not in self.reaches else x + self.reaches[river, reach]

    def called(self, i: int) -> str:
        """A cross section as the user finds it: its river station, and the reach where that is not the first one."""
        river, reach, rs = self.sections[i]
        first = next(iter(self.reaches))
        return rs if (river, reach) == first else f"{rs} of {reach if river == first[0] else f'{river}, {reach}'}"


def _next_reaches(r: Reader, first: tuple[str, str], peak: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """The reaches that a flood runs through from the first one on, each with the feet from the last cross section above the junction to its own first one. Where the river parts, the larger flow. peak: the
    highest flow at the upper end of each reach."""
    at, out = r.get("Geometry/River Centerlines/Attributes"), {first: 0.0}
    if at is None or not {"US Name", "Junction to US XS", "DS XS to Junction"} <= set(at.dtype.names or ()):
        return out
    ends = {(text(a["River Name"]), text(a["Reach Name"])): a for a in at}
    here = ends.get(first)
    while here is not None and text(here["DS Type"]) == "Junction":
        below = [k for k, a in ends.items() if text(a["US Type"]) == "Junction" and text(a["US Name"]) == text(here["DS Name"]) and k in peak and k not in out]
        if not below:
            break
        k = max(below, key=lambda k: peak[k])
        out[k] = ((number(here["DS XS to Junction"]) or 0.0) + (number(ends[k]["Junction to US XS"]) or 0.0)) * r.ft
        here = ends[k]
    return out


def _one(r: Reader) -> None:
    f, c = r.f, r.c
    at, xs = r.get("Geometry/Cross Sections/Attributes"), f.get(f"{SERIES}/Cross Sections")
    if at is None or xs is None or "Water Surface" not in xs or c.kind == "2d":
        return
    c.kind = "1d"
    river = [(text(a["River"]), text(a["Reach"])) for a in at]
    rs = np.array([station(a["RS"]) or 0.0 for a in at])
    info, v = r.get("Geometry/Cross Sections/Station Elevation Info"), r.get("Geometry/Cross Sections/Station Elevation Values")
    ni, nv = r.get("Geometry/Cross Sections/Manning's n Info"), r.get("Geometry/Cross Sections/Manning's n Values")
    q, h = xs["Flow"][()].astype(float) * r.cfs, r.levels
    dam = c.dam.get("name", "") if c.dam.get("where") == "inline" else ""
    main = next((k for k in dict.fromkeys(river) if dam.startswith(f"{' '.join(k)} ")), None)  # the reach that the dam stands in
    dam_rs = station(dam.split()[-1]) if main else None
    main = main or max(dict.fromkeys(river), key=river.count)
    of = {reach: sorted((i for i, k in enumerate(river) if k == reach), key=lambda i: -rs[i]) for reach in dict.fromkeys(river)}
    st = r.get("Geometry/Structures/Attributes")
    joined = _next_reaches(r, main, {k: float(np.abs(q[:, i[0]]).max()) for k, i in of.items()})
    through_dam = 0.0  # feet from the last section above the dam to the first one below it
    if dam_rs is not None:
        above = [i for i in of[main] if rs[i] > dam_rs]
        through_dam = (number(at[above[-1]]["Len Channel"]) or 0.0) * r.ft if above else 0.0
        _above_the_dam(r, above)
        of[main] = [i for i in of[main] if rs[i] < dam_rs] or of[main]
    keep = [i for reach in joined for i in of[reach]]
    after = np.cumsum([len(of[reach]) for reach in joined])[:-1]  # the first section below each junction
    len_ = np.array([number(at[i]["Len Channel"]) or 0.0 for i in keep]) * r.ft
    len_[after - 1] = list(joined.values())[1:]
    s = np.concatenate([[0.0], np.cumsum(len_[:-1])])
    added, top_rs = {}, None
    for reach in reversed(joined):
        added[reach] = 0.0 if top_rs is None else top_rs + 1.0 - rs[of[reach][-1]]
        top_rs = rs[of[reach][0]] + added[reach]
    way = Way({k: added[k] for k in joined}, [(*river[i], text(at[i]["RS"])) for i in keep], np.array([rs[i] + added[river[i]] for i in keep]), s)
    geo = [slots.without(v[int(info[i][0]):int(info[i][0]) + int(info[i][1])].astype(float) * r.ft) for i in keep]
    low = np.array([g[:, 1].min() for g in geo])
    between = [g[(g[:, 0] >= (number(at[i]["Left Bank"]) or 0.0) * r.ft - 0.01) & (g[:, 0] <= (number(at[i]["Right Bank"]) or 0.0) * r.ft + 0.01), 1] for i, g in zip(keep, geo)]
    top = h[:, keep].max(axis=0)
    ends = np.array([[g[0, 1], g[-1, 1]] for g in geo])
    ends[_over_the_side(r, way.sections) | _at_another(r, keep)] = np.inf
    ends = ends.min(axis=1)
    built = np.array([x for x in (way.at(text(a["River"]), text(a["Reach"]), a["RS"]) for a in (st if st is not None else ())) if x is not None])
    across = ((built[:, None] < way.rs[:-1]) & (built[:, None] > way.rs[1:])).any(axis=0) if len(built) else np.zeros(max(len(keep) - 1, 0), bool)
    across[after - 1] = True  # a junction
    c.mesh = {"reach": " and on through ".join(", ".join(k) for k in joined), "left_out": _left_out(r, joined), "cells": len(keep), "cell_ft": float(np.median(len_[:-1])) if len(keep) > 1 else None, "longest_gap_ft": float(len_[:-1].max()) if len(keep) > 1 else None, "path_ft": float(s[-1]),
              "edge_cells": len(keep), "edge_wet": int((top > ends + 0.05).sum()), "edge_deepest_ft": float(max((top - ends).max(), 0.0)), "low_ft": float(low.min()), "high_ft": float(low.max()),
              "zero_lengths": int((np.delete(len_[:-1], after - 1) <= 0).sum()), "deepest_ft": float((top - low).max()), **_lengths(r, way, keep, len_, across, np.array([np.ptp(g[:, 0]) for g in geo]))}
    over = np.flatnonzero(top > ends + 0.05)
    c.mesh["edge_at"] = [[way.called(i), round(float(top[i] - ends[i]), 1)] for i in over[np.argsort(-(top - ends)[over])][:8]]
    if gone := _sideways(r, way):
        c.mesh["sideways"] = gone
    if len(keep) > 1:
        i = int(np.argmax(len_[:-1]))
        c.mesh["longest_gap_at"] = [way.called(i), way.called(i + 1)]
    k = np.unique([int(np.argmin(np.abs(s - x))) for x in np.linspace(0, s[-1], PLACES)])
    c.mesh["stations"], c.mesh["path_rs"] = [way.called(i) for i in k], [way.called(i) for i in range(len(keep))]
    c.s, c.flow, c.level = s[k], q[:, [keep[i] for i in k]], np.fmax(h[:, [keep[i] for i in k]], low[k])
    p = c.flow.argmax(axis=0)
    x = {n: np.full(len(k), np.nan) for n in ("area", "width", "low_width", "flow_area", "flow_width", "n", "channel", "n_channel", "n_beside")}
    banks = np.array([[number(at[i][q]) or 0.0 for q in ("Left Bank", "Right Bank")] for i in keep]) * r.ft
    for j, i in enumerate(k):
        x["channel"][j] = banks[i][1] - banks[i][0]
        x["area"][j], x["width"][j] = wetted(geo[i], c.level[p[j], j])
        x["low_width"][j] = wetted(geo[i], c.level[0, j])[1]  # the river before the flood
        x["flow_area"][j], x["flow_width"][j] = _moving(r, keep[i], c.level[p[j], j]) or (x["area"][j], x["width"][j])
        if ni is not None and nv is not None:
            w = nv[int(ni[keep[i]][0]):int(ni[keep[i]][0]) + int(ni[keep[i]][1])].astype(float)
            w[:, 0] *= r.ft
            x["n"][j] = mean_n(geo[i], w, c.level[p[j], j])
            g = geo[i]
            inside = (g[:, 0] >= banks[i][0] - 0.01) & (g[:, 0] <= banks[i][1] + 0.01)
            high = float(g[:, 1].max())
            if inside.sum() > 1:
                x["n_channel"][j] = mean_n(g[inside], w, high + 1)
            if (~inside).sum() > 1:
                x["n_beside"][j] = mean_n(np.column_stack([g[:, 0], np.where(inside, high + 9, g[:, 1])]), w, c.level[p[j], j])
    c.along = {"bed": low[k], "top": top[k], "q_peak": c.flow.max(axis=0), "t_peak": c.t[p], "t_top": c.t[c.level.argmax(axis=0)], **x, "path_s": s, "path_bed": low, "path_top": top,
               "path_channel": np.array([g.min() if len(g) else z for g, z in zip(between, low)]), "path_swings": _in_the_flood(np.nan_to_num(q[:, keep]), c.t)}
    _losses(c, at, keep)
    stands = across.copy()
    stands[after - 1] = False
    r.river = SimpleNamespace(keep=keep, way=way, geo=geo, across=across, stands=stands, through_dam=through_dam, gap=len_, top=top, peak=np.nan_to_num(np.abs(q[:, keep])).max(axis=0),
                              late=h[-LATE:, keep], last=np.nan_to_num(h[:, keep[-1]], nan=-9e9))
    c.mesh.update(n_10=_pct(x["n"], 10), n_50=_pct(x["n"], 50), n_90=_pct(x["n"], 90))
    same = geometry.copied(geo)
    if same:
        a, b, down = same
        c.mesh["copied"] = {"first": a, "last": b, "rs": [way.called(a), way.called(b)], "down_ft": down, "ft": float(s[b] - s[a])}
    if c.dam.get("where") == "connection" and _above_the_reach(r, " ".join(main)) not in (c.dam.get("up") or "", c.dam.get("down") or ""):
        c.mesh["apart"] = True  # the dam or levee stands between two storage areas, and this river is somewhere else
    _joins_1d(r, way, {k: q[:, i[-1]] for k, i in of.items() if k not in joined})
    _roads_1d(r, way, q[:, keep])
    _falls_1d(r, way)
    _starts_1d(r, main)
    c.series.setdefault("dam_flow", q[:, keep[0]])
    c.series["out_flow"] = q[:, keep[-1]]
    if dam_rs is not None:
        _passes(c, q[:, keep[0]])


def _passes(c: Case, below: np.ndarray) -> None:
    """How long the flow over the dam, which HEC-RAS works out afterwards from the levels on both sides, is another than the flow in the river just below. At a dam in New Hampshire HEC-RAS 6.6 let
    135 cfs through for hours and wrote 555 beside it. Both are evened out over a quarter of an hour, so that a moment of a rising flood does not count."""
    q, dt = c.series["dam_flow"], float(np.median(np.diff(c.t))) if len(c.t) > 4 else 0.0
    if not dt > 0 or len(q) != len(below):
        return
    n = max(int(round(0.25 / dt)) | 1, 3)
    even = lambda v: np.convolve(np.pad(v, n // 2, mode="edge"), np.full(n, 1 / n), "valid")  # noqa: E731
    a, b = even(np.nan_to_num(q)), even(np.nan_to_num(below))
    off = np.abs(a - b)
    apart = off > 0.1 * max(float(np.abs(q).max()), float(np.abs(below).max()), 1e-9)
    if apart.sum() >= 3:
        k = int(np.where(apart, off, 0.0).argmax())
        c.dam["apart"] = {"hours": float(apart.sum() * dt), "at_hr": float(c.t[k]), "formula_cfs": float(a[k]), "passes_cfs": float(b[k]),
                          "pool_ft": float(c.series["pool"][k]) if len(c.series.get("pool", ())) == len(q) else None}


def _cuts(r: Reader) -> list[ridges.Section]:
    """The cross sections of the river with their highest water, and with the ground that the model itself keeps still."""
    river, at = r.river, r.get("Geometry/Cross Sections/Attributes")
    ni, nv, bi, bv = (r.get(f"Geometry/Cross Sections/{k}") for k in ("Manning's n Info", "Manning's n Values", "Ineffective Info", "Ineffective Blocks"))
    levees = ("Left Levee Sta", "Left Levee Elev", "Right Levee Sta", "Right Levee Elev")
    cuts = []
    for i, g, h in zip(river.keep, river.geo, river.top):
        n = nv[int(ni[i][0]):int(ni[i][0]) + int(ni[i][1])].astype(float) * [r.ft, 1.0] if ni is not None and nv is not None else None
        blocks = [(b["Left Sta"] * r.ft, b["Right Sta"] * r.ft, road_tables.rim(b) * r.ft, b["Permanent"]) for b in bv[int(bi[i][0]):int(bi[i][0]) + int(bi[i][1])]] if bi is not None and bv is not None else []
        banks = tuple((number(at[i][k]) or 0.0) * r.ft for k in ("Left Bank", "Right Bank"))
        stands = [float(at[i][k]) * r.ft for k in levees] if levees[0] in at.dtype.names else None
        cuts.append(ridges.Section(g, banks, float(h), n, blocks, (stands[:2], stands[2:]) if stands else None))
    return cuts


def _behind(r: Reader) -> None:
    """The worst stretch where a 1D model floods ground behind a ridge, and no section above shows how the water gets there: ridges.stretch."""
    river = getattr(r, "river", None)
    if river is None:
        return
    cuts = _cuts(r)
    found = ridges.stretch(cuts, river.gap[:-1], _opposite(r, river.keep, cuts))
    if found:
        r.c.mesh["behind"] = {**found, "rs": [river.way.called(found[k]) for k in ("first", "last")]}


def _in_the_flood(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """How much the flow jumps up and down at every cross section (ras_read.swinging) while at least two fifths of its peak are in the river. A small flow that jumps before the flood or after it does no harm."""
    more = swinging(q, t)
    if len(more) != q.shape[1]:
        return np.zeros(q.shape[1])
    for i in np.flatnonzero(more > 0.25):
        there, a = np.flatnonzero(q[:, i] >= 0.4 * q[:, i].max()), max(i - 1, 0)
        part = swinging(q[there[0]:there[-1] + 1, a:i + 2], t[there[0]:there[-1] + 1])
        more[i] = min(more[i], part[i - a]) if len(part) > i - a else 0.0
    return more


def _still(r: Reader) -> None:
    """How much of the ground beside the channel a 1D model keeps still, as ineffective ground or behind levees: ridges.kept_still."""
    river = getattr(r, "river", None)
    still = ridges.kept_still(cuts := _cuts(r)) if river is not None else None
    if still:
        r.c.mesh["still"] = {**still, "at": [[str(river.way.called(i)), round(cuts[i].level, 2), [[round(v, 2) for v in q] for q in ridges.shut(cuts[i])]] for i in still["at"]]}


def _held(r: Reader) -> None:
    """A level that is given at the lower end of a 1D model, beside the level that the last cross section needs for the largest flow there at the slope of the valley."""
    river, c = getattr(r, "river", None), r.c
    if river is None or (c.ends.get("outlet") or {}).get("kind") != "stage hydrograph":
        return
    s, bed, flow = c.along["path_s"], c.along["path_bed"], float(river.peak[-1])
    near = s >= s[-1] - max(0.2 * (s[-1] - s[0]), 5280.0)
    if near.sum() < 3 or not flow > 0:
        return
    slope = max(-float(np.polyfit(s[near], bed[near], 1)[0]), 2e-5)
    given = river.last[np.abs(river.last - bed[-1]) < 1000.0]
    if len(given):
        c.ends["held"] = {"level_ft": float(given.max()), "least_ft": float(given.min()), "bed_ft": float(bed[-1]), "normal_ft": ridges.level_of(_cuts(r)[-1], flow, slope), "flow_cfs": flow, "slope": slope,
                          "rs": river.way.called(len(s) - 1)}


def _switches(r: Reader) -> None:
    """The place where ground beside the stream began or stopped to carry flow with all of its depth at once, when the run broke off or HEC-RAS did not settle there. HEC's manual names that among the usual reasons for it
    ("Model Stability"): of an ineffective area that is not permanent, or of what lies behind a levee."""
    river, c = getattr(r, "river", None), r.c
    named = {str(q["cell"]).rstrip("*"): q for q in c.quality.get("cells") or []}
    if river is None or c.finished is None or (c.finished and not named):
        return
    found = []
    for i, cut in enumerate(_cuts(r)):
        rs = river.way.called(i)
        near = [named.get(str(river.way.called(k)).rstrip("*")) or {} for k in (i - 1, i, i + 1) if 0 <= k < len(river.keep)]
        steps, off = (max((q.get(k) or 0 for q in near), default=0) for k in ("steps", "error_ft"))
        h = river.late[:, i]
        h = h[np.abs(h - cut.ground[:, 1].min()) < 1000.0]  # the last level of a run that broke off can be any number
        for q in ridges.switches(cut):
            passes = len(h) and h.min() - NEAR_FT <= q["level_ft"] <= h.max() + NEAR_FT
            if passes if not c.finished else steps:
                found.append({"at": i, "rs": rs, "steps": steps, "error_ft": off, "falls": bool(len(h) and h[-1] < h[0]), **q})
    best = max(found, key=lambda q: q["gain"], default=None)
    if best:
        c.mesh["switches"] = {**best, "level_ft": best["level_ft"] / r.ft, "unit": "m" if r.si else "ft"}  # the level as the model has it, so that it can be found there


def _drawn(r: Reader, keep: list[int], cuts: list[ridges.Section]) -> tuple[list, list[float]]:
    """(the lines of the sections on the map, None where one is not drawn to scale; how much of each section's width its line shows), in feet. OpenEAP adds strips past the end of a section that are not on
    the map, for the rest of a road's crest and for the room of a side valley. Each is ineffective ground, and the first of them begins where the line ends."""
    import shapely

    info, pts = r.get("Geometry/Cross Sections/Polyline Info"), r.get("Geometry/Cross Sections/Polyline Points")
    wide = [float(c.ground[-1, 0] - c.ground[0, 0]) for c in cuts]
    lines = [shapely.LineString(pts[int(info[i][0]):int(info[i][0]) + int(info[i][1])] * r.ft) if info is not None and pts is not None and int(info[i][1]) > 1 else None for i in keep]
    for i, (s, c) in enumerate(zip(lines, cuts)):
        if s is not None and s.length < wide[i] - 1.0 and any(abs(b[0] - c.ground[0, 0] - s.length) < 1.0 for b in c.blocks):
            wide[i] = s.length
    return [s if s is not None and w > 0 and abs(s.length / w - 1) < 0.1 else None for s, w in zip(lines, wide)], wide


ROOM_STRETCHES = 5  # stretches between two cross sections with nothing built between them, for a word about the whole model


def _room(r: Reader) -> None:
    """How much of the flood the model holds between its cross sections at the highest water, and how much the ground between their lines on the map has room for. HEC-RAS multiplies the mean of two flow
    areas with the reach length on that side, so it holds what the valley does only where that length is the ground between the two lines divided by their mean width. From the middle of one overbank to the
    middle of the next it is further wherever a wide section follows a narrow one. At a road the ground from one side of its bank to the other counts too. OpenEAP's sections stand at the two feet of the
    bank: for HEC-RAS that stretch is as short as the road is wide, and the rest of it belongs to the stretches above and below. The water on the slopes of 12 such banks came to 0.8 to 0.9 of a flood
    without a bank there, by the cells of the same dams' 2D models."""
    import shapely
    from shapely.ops import substring

    river, at = getattr(r, "river", None), r.get("Geometry/Cross Sections/Attributes")
    if river is None:
        return
    cuts = _cuts(r)
    lines, wide = _drawn(r, river.keep, cuts)

    def part(i: int, a: float, b: float) -> tuple[float, np.ndarray]:
        """(flow area, line on the map) of section i from station a to b."""
        g = cuts[i].ground
        x = np.r_[a, g[(g[:, 0] > a) & (g[:, 0] < b), 0], b]
        return wetted(np.column_stack([x, np.interp(x, *g.T)]), cuts[i].level)[0], shapely.get_coordinates(substring(lines[i], *((np.array([a, b]) - g[0, 0]) / wide[i]), normalized=True))

    has = []  # (acre-feet in the model, by the ground, number of the upper section)
    for k in np.flatnonzero(~river.across | river.stands):
        if lines[k] is None or lines[k + 1] is None:
            continue
        cut = []
        for i in (k, k + 1):
            first, last = float(cuts[i].ground[0, 0]), float(min(cuts[i].ground[-1, 0], cuts[i].ground[0, 0] + wide[i]))
            left, right = (min(max(x, first), last) for x in cuts[i].banks)
            cut.append([(b - a, *part(i, a, b)) if b > a else (0.0, 0.0, np.empty((0, 2))) for a, b in ((first, left), (left, right), (right, last))])
        held = np.zeros(2)  # in the model, by the ground
        for one, other, name in zip(*cut, ("Len Left", "Len Channel", "Len Right")):
            width, area, far = (one[0] + other[0]) / 2, (one[1] + other[1]) / 2, (number(at[river.keep[k]][name]) or 0.0) * r.ft
            ring = np.vstack([one[2], other[2][::-1]])
            true = shapely.make_valid(shapely.Polygon(ring)).area / width if name != "Len Channel" and width > 1.0 and len(ring) > 2 else far
            held += area * np.array([far, true])
        if held[1] > 0:
            has.append((*(held / 43560.0), int(k)))
    if sum(not river.stands[q[2]] for q in has) >= ROOM_STRETCHES:
        parts: list[list] = []  # a road's own stretch together with the two beside it
        for q in has:
            joined = parts and parts[-1][3] == q[2] and (river.stands[q[2]] or river.stands[q[2] - 1])
            parts[-1:] = [[parts[-1][0] + q[0], parts[-1][1] + q[1], parts[-1][2], q[2] + 1]] if joined else [*parts[-1:], [*q, q[2] + 1]]
        most = max(parts, key=lambda q: abs(q[0] - q[1]))
        r.c.mesh["room"] = {"model_acft": float(sum(q[0] for q in has)), "ground_acft": float(sum(q[1] for q in has)), "most_acft": [float(q) for q in most[:2]],
                            "most_at": [river.way.called(most[2]), river.way.called(most[3])]}


def _opposite(r: Reader, keep: list[int], cuts: list[ridges.Section]) -> Callable[[int, int, np.ndarray], np.ndarray]:
    """onto(i, j, stations): what lies opposite to these stations of section i in section j. By the sections' lines on the map. Where those are not drawn to scale: as far beyond the bank as there."""
    import shapely

    lines, wide = _drawn(r, keep, cuts)

    def onto(i: int, j: int, x: np.ndarray) -> np.ndarray:
        if lines[i] is not None and lines[j] is not None:
            there = shapely.line_interpolate_point(lines[i], (x - cuts[i].ground[0, 0]) / wide[i], normalized=True)
            return cuts[j].ground[0, 0] + shapely.line_locate_point(lines[j], there, normalized=True) * wide[j]
        (a, b), (c, d) = cuts[i].banks, cuts[j].banks
        return np.where(x < a, x - a + c, np.where(x > b, x - b + d, c + (x - a) / max(b - a, 1e-6) * (d - c)))

    return onto


def _tables(r: Reader, of: str) -> tuple:
    """The tables that HEC-RAS makes of the cross sections ("XSEC") or of the finite volume solver's cells ("Cell"), as they stand in the file: (where each begins and how long it is, all of them). None for one that isn't there."""
    g = road_tables.hydraulic(r.f, "Cross Sections") or {}
    return g.get(f"{of} Info"), g.get(f"{of} Value")


def _above_the_dam(r: Reader, above: list[int]) -> None:
    """The cross sections above the dam (numbers, downstream) hold water of the reservoir too. It is added to the storage area's curve: a model made with care has taken it off there."""
    c, more = r.c, 0.0
    if not above or not c.reservoir.get("curve"):
        return
    z, v = np.array(c.reservoir["curve"], float).T
    cells, table = _tables(r, "Cell")
    if cells is not None and table is not None and len(cells) > max(above):  # the finite volume solver's own tables: level, volume, area
        for first, n in cells[()][above][:, :2]:
            level, volume, area = table[int(first):int(first) + int(n)].astype(float).T[:3]
            more = more + (np.interp(z / r.ft, level, volume) + np.maximum(z / r.ft - level[-1], 0.0) * area[-1]) * r.ft**3
    else:
        at, info, ground = (r.get(f"Geometry/Cross Sections/{k}") for k in ("Attributes", "Station Elevation Info", "Station Elevation Values"))
        geo = [ground[int(info[i][0]):int(info[i][0]) + int(info[i][1])].astype(float) * r.ft for i in above]
        wet = np.array([[wetted(g, h)[0] for h in z] for g in geo])
        for i, up, down in zip(above[:-1], wet[:-1], wet[1:]):
            more = more + (up + down) / 2 * (number(at[i]["Len Channel"]) or 0.0) * r.ft
    c.reservoir["curve"] = np.column_stack([z, v + more / 43560.0]).tolist()


def _over_the_side(r: Reader, sections: list[tuple[str, str, str]]) -> np.ndarray:
    """(section, 0 left and 1 right): where a lateral structure runs along that end of the sections. Water above the end goes over it, and does not stand against HEC-RAS's glass wall."""
    out, at, runs = np.zeros((len(sections), 2), bool), r.get("Geometry/Structures/Attributes"), r.f.get(f"{SERIES}/Lateral Structures")
    if at is None or runs is None or "LW HW Position" not in at.dtype.names:
        return out
    for a in at:
        if text(a["Type"]).lower().startswith("lateral") and 0 <= int(a["LW HW Position"]) <= 3:
            river, reach = text(a["River"]), text(a["Reach"])
            along = runs.get(f"{river} {reach} {text(a['RS'])}/HW TW Segments/Headwater River Stations")
            beside = {(river, reach, text(x)) for x in along[()]} if along is not None else set()
            out[[x in beside for x in sections], int(a["LW HW Position"]) // 2] = True  # 0 and 1: left, 2 and 3: right
    return out


def _at_another(r: Reader, keep: list[int]) -> np.ndarray:
    """(section, 0 left and 1 right): where the way on past that end meets another cross section within MEETS_FT. At the inside of a bend the sections stand together like the spokes of a wheel: the ground farther on belongs to the
    next one, and no water is missing."""
    info, at, out = r.get("Geometry/Cross Sections/Polyline Info"), r.get("Geometry/Cross Sections/Polyline Points"), np.zeros((len(keep), 2), bool)
    if info is None or at is None:
        return out
    lines = [at[int(a):int(a) + int(n)].astype(float) * r.ft for a, n, *_ in info]
    tree = STRtree([LineString(q) if len(q) > 1 else LineString() for q in lines])
    for i, k in enumerate(keep):
        q = lines[k][np.r_[True, np.hypot(*np.diff(lines[k], axis=0).T) > 0]] if len(lines[k]) > 1 else ()
        for side, (end, before) in enumerate(((q[0], q[1]), (q[-1], q[-2])) if len(q) > 1 else ()):
            on = (end - before) / np.hypot(*(end - before))
            out[i, side] = any(j != k for j in tree.query(LineString([end, end + MEETS_FT * on]), predicate="intersects").tolist())
    return out


def _sideways(r: Reader, way: Way) -> list[dict]:
    """What runs out of the river over each lateral structure (a levee, a bank) and where the model puts it: "to" is empty where it takes the water out for good. What comes back counts against it."""
    at, runs, t = r.get("Geometry/Structures/Attributes"), r.f.get(f"{SERIES}/Lateral Structures"), r.get(f"{SERIES}/Time")
    if at is None or runs is None or t is None or "DS Type" not in at.dtype.names:
        return []
    out = []
    for a in at:
        where, x = [text(a[k]) for k in ("River", "Reach", "RS")], way.at(text(a["River"]), text(a["Reach"]), a["RS"])
        d = runs.get(f"{' '.join(where)}/Structure Variables") if text(a["Type"]).lower().startswith("lateral") and x is not None else None
        cols = [text(k[0]) for k in d.attrs.get("Variable_Unit", ())] if d is not None else []
        if "Total Flow" in cols:
            q = np.nan_to_num(d[()][:, cols.index("Total Flow")].astype(float)) * r.cfs
            to = text(a["DS SA/2D"]) or ", ".join(k for k in (text(a[f"DS {n}"]) for n in ("River", "Reach", "RS")) if k)
            out.append({"rs": where[2], "s_ft": round(float(np.interp(-x, -way.rs, way.s)), 1), "to": to, "peak_cfs": round(float(q.max()), 1), "acft": round(float(np.trapezoid(q, t.astype(float) * 86400.0)) / 43560, 2)})
    return out


def _carries(r: Reader, i: int) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(levels, areas, widths) of the part of section i that carries the flow, without the water that only stands there: from the table HEC-RAS makes of every section."""
    info, v = _tables(r, "XSEC")
    if info is None or v is None or i >= len(info):
        return None
    cols, (first, n) = _columns(v), info[i][:2]
    if n < 2 or not {"Elevation", "Area LOB", "Area Chan", "Area ROB", "Top Width"} <= set(cols):
        return None
    t = v[int(first):int(first) + int(n)].astype(float)
    of = lambda *names: sum(t[:, cols.index(k)] for k in names)  # noqa: E731
    return of("Elevation") * r.ft, of("Area LOB", "Area Chan", "Area ROB") * r.ft**2, of("Top Width") * r.ft


def _moving(r: Reader, i: int, h: float) -> Optional[tuple[float, float]]:
    """(area, width) of that part of section i at level h."""
    t = _carries(r, i)
    if t is None:
        return None
    area, width = (float(np.interp(h, t[0], x)) for x in t[1:])
    return (area, width) if area > 0 and width > 0 else None


SMALLER, ONE_ROAD_FT = 0.6, 300.0  # a section with more of the room than this of the one above it squeezes nothing; narrow sections so close together are one place


def _narrow(r: Reader) -> None:
    """The same as `_squeezed` in 1D: cross sections that more water goes through than fits with the water that stands above them. In a single narrow section, as along the top of a road, the finite volume
    solver holds the water as high as above it, as if nothing had to be spent on speeding it up. What passes a structure of the model has a formula of its own."""
    at, c, xs = getattr(r, "river", None), r.c, r.f.get(f"{SERIES}/Cross Sections")
    if at is None or xs is None or len(at.keep) < 3:
        return
    q, h = (np.nan_to_num(x[:, at.keep]) for x in (xs["Flow"][()].astype(float) * r.cfs, r.levels))
    tables = [_carries(r, i) for i in at.keep]
    if any(t is None for t in tables):
        return
    room = lambda i, z: float(np.interp(z, tables[i][0], tables[i][1]))  # noqa: E731

    def fits(i: int, energy: float, below: float) -> float:
        z = np.linspace(min(max(below, float(at.geo[i][:, 1].min())), energy), energy, 80)
        return float((np.interp(z, *tables[i][:2]) * np.sqrt(TWO_G * (energy - z))).max())

    found, most = [], float(np.abs(q).max())
    for i in range(1, len(at.keep) - 1):
        t = int(np.abs(q[:, i]).argmax())
        peak, high, own, low = abs(float(q[t, i])), float(h[t, i - 1]), float(h[t, i]), float(h[t, i if at.across[i] else i + 1])
        if at.across[i - 1] or peak <= TIGHT_PART * most or high - low < STEP_DOWN_FT or room(i, own) > SMALLER * room(i - 1, high):
            continue
        energy = high + min((abs(float(q[t, i - 1])) / max(room(i - 1, high), 1e-6)) ** 2 / TWO_G, 30.0)
        most_, now = fits(i, energy, -np.inf), fits(i, energy, low)
        if peak < TIGHT * now:
            continue
        a, b = energy, energy + 1.0
        while fits(i, b, low) < peak and b < energy + 200.0:
            b = energy + 2 * (b - energy)
        for _ in range(20):
            x = (a + b) / 2
            a, b = (a, x) if fits(i, x, low) >= peak else (x, b)
        found.append({"at": i, "s_ft": float(at.way.s[i]), "flow_cfs": peak, "place_cfs": peak, "fits_cfs": now, "most_cfs": most_, "higher_ft": b - energy, "above_ft": high, "own_ft": own, "below_ft": low, "energy_ft": energy,
                      "bottom_ft": float(at.geo[i][:, 1].min()), "wide_ft": float(np.interp(own, tables[i][0], tables[i][2])), "hr": float(c.t[t]), "cell_ft": ONE_ROAD_FT / 2})
    kept: list[dict] = []
    for x in sorted(found, key=lambda x: -x["flow_cfs"] * x["higher_ft"]):
        if all(abs(x["s_ft"] - y["s_ft"]) > ONE_ROAD_FT for y in kept):
            kept.append(x)
    if kept:
        c.mesh["squeezes"] = kept[:6]


def _joins_1d(r: Reader, way: Way, others: dict[tuple[str, str], np.ndarray]) -> None:
    """The side streams of a 1D model. HEC-RAS leaves those that are only a hydrograph out of the result file, so they come from the flow file beside it. others: the flow at the lower end of the reaches
    beside the flood's way. Those that end at one of its junctions join it there."""
    c, joins, places = r.c, [], dict(zip(way.sections, way.s))
    for b in boundaries(r.beside("Flow")):
        if b["kind"] in ("lateral", "uniform") and (b["river"], b["reach"], b["rs"]) in places and b["values"] and b["step_hr"] and not b["dss"]:
            q = np.nan_to_num(np.array(b["values"]))
            joins.append((float(places[b["river"], b["reach"], b["rs"]]), np.interp(c.t, np.arange(len(q)) * b["step_hr"], q) * r.cfs))
    at = r.get("Geometry/River Centerlines/Attributes") if len(way.reaches) > 1 else None
    starts = {text(a["US Name"]): (text(a["River Name"]), text(a["Reach Name"])) for a in at if text(a["US Type"]) == "Junction"} if at is not None else {}
    starts = {name: k for name, k in starts.items() if k in way.reaches}
    for a in at if at is not None else ():
        k, below = (text(a["River Name"]), text(a["Reach Name"])), starts.get(text(a["DS Name"])) if text(a["DS Type"]) == "Junction" else None
        if below and k in others:
            joins.append((float(next(s for s, x in zip(way.s, way.sections) if x[:2] == below)), np.nan_to_num(others[k])))
    if joins:
        c.series["in_flow"] = np.sum([q for _, q in joins], axis=0)
        c.ends["lines"] = [{"name": f"side stream at {s:,.0f} ft", "kind": "flow hydrograph", "peak_cfs": float(q.max()), "acft": _acft(c.t, q), "s_ft": s} for s, q in joins]
        _sides(c, joins)


def _starts_1d(r: Reader, main: tuple[str, str]) -> None:
    """The flow that the river starts with at its upper end, and the first flow of the hydrograph that comes in there."""
    text_ = r.beside("Flow")
    first = [(station(x["rs"]) or 0.0, x["flow"]) for x in first_flows(text_) if (x["river"], x["reach"]) == main]
    comes = next((b for b in boundaries(text_) if b["kind"] == "flow" and (b["river"], b["reach"]) == main and b["values"] and not b["dss"]), None)
    if first and comes and max(first)[0] == station(comes["rs"]):
        r.c.ends.update(starts_cfs=max(first)[1] * r.cfs, comes_in_cfs=float(comes["values"][0]) * r.cfs)


def _losses(c: Case, at: np.ndarray, keep) -> None:
    """The loss coefficients of the cross sections for unsteady flow. There are none unless somebody enters them. at: HEC-RAS's table of the sections."""
    if "Contr (USF)" not in (at.dtype.names or ()):
        return
    narrows, widens = (np.array([number(at[i][k]) or 0.0 for i in keep]) for k in ("Contr (USF)", "Expan (USF)"))
    loss, apart = np.maximum(narrows, widens), np.abs(narrows - widens)
    if loss.any():
        c.along["path_loss"] = loss
    if apart.max() >= 0.1:
        j = int(apart.argmax())
        c.mesh["loss_apart"] = {"many": int((apart >= 0.1).sum()), "at": j, "contraction": float(narrows[j]), "expansion": float(widens[j])}


UNDER_POND_FT = 0.3  # so much lower than the pond a written level above a road matters
PART_OF_ROAD = 0.9  # of the flow over a road: with more of it counted the rest does not matter


def _part_of_road(lines: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]], ft: float, above: float, below: float) -> Optional[dict]:
    """Where one of a road's two lines lets over less than the whole road would at the highest water, HEC-RAS counts only a part of the road. lines: road_tables.crests, in the model's units of `ft` feet;
    above, below: the highest water at the sections beside the road. None where all of it counts, or nearly all, and where the water below the road holds the water above it."""
    if lines is None:
        return None
    up, down, road = lines[0] * ft, lines[1] * ft, np.column_stack((lines[2] * ft, np.full(len(lines[2]), -np.inf)))
    wet = lambda z, level: (z[:, 0] < level) & (z[:, 1] < level)  # noqa: E731
    over = lambda z, level: 2.6 * road_tables.CREST_STEP * ft * float(np.sum((level - z[wet(z, level), 0]) ** 1.5))  # noqa: E731
    least = min(up, down, key=lambda z: over(z, above))
    whole, counted = over(road, above), over(least, above)
    if counted >= PART_OF_ROAD * whole:
        return None
    levels = np.linspace(float(road[:, 0].min()), above, 100)
    high = above - float(np.interp(counted, [over(road, z) for z in levels], levels))  # the whole road would let the same flow over at that much less water
    whole_ft, ft_ = (float(wet(z, above).sum()) * road_tables.CREST_STEP * ft for z in (road, least))
    return None if above - below < high else {"whole_cfs": whole, "cfs": counted, "whole_ft": whole_ft, "ft": ft_, "high_ft": high}


def _under_the_pond(r: Reader, t: road_tables.Table, i: int, ponds: dict[int, np.ndarray]) -> Optional[dict]:
    """Where HEC-RAS writes a lower level for the section right above a road than its solver has in the pond there (ras_read.above_roads): both at the highest water, how far the stream's bed falls under the road,
    and how much higher the pond stands than the road's own table asks for (road_tables.pond_over) with the flow of that moment or the largest one. i: the number of that section on the flood's way. None where the two
    levels are about the same."""
    j, below = r.river.keep[i], r.river.keep[i + 1]
    if j not in ponds:
        return None
    pond, written = ponds[j] * r.ft, r.f[f"{SERIES}/Cross Sections/Water Surface"][:, j].astype(float) * r.ft
    k = int(np.nan_to_num(pond, nan=-np.inf).argmax())
    if pond[k] - written.max() < UNDER_POND_FT:
        return None
    q, tail = r.f[f"{SERIES}/Cross Sections/Flow"][:, j].astype(float), r.levels[:, below]
    start = road_tables.settled(q)
    two = [road_tables.section(r.f, x, r.ft) for x in (r.river.keep[i - 1], j)] if i and "Geometry/Cross Sections/Manning's n Info" in r.f else None

    def needs(n: int) -> tuple[float, float]:
        """The level for the flow of this moment, and that flow."""
        flow, stands = abs(float(q[n])), float(tail[n])
        level = max(t.level(flow, stands / r.ft) * r.ft, stands)
        return road_tables.pond_over(*two, flow * r.cfs, level) if two else level, flow

    level, flow = max(needs(n) for n in {k, start + int(np.abs(q[start:]).argmax())})
    return {"pond_ft": float(pond[k]), "written_ft": float(written.max()), "falls_ft": float(r.river.geo[i][:, 1].min() - r.river.geo[i + 1][:, 1].min()),
            "high_ft": float(pond[k] - level), "flow_cfs": flow * r.cfs}


def _roads_1d(r: Reader, way: Way, q: np.ndarray) -> None:
    """The bridges and culverts with the flow that came to each, held against the table HEC-RAS had made for it. q: the flows of the sections."""
    out, lines, top, ponds = [], road_tables.crests(r.f), r.river.top, above_roads(r.f)
    begins = [(at, x["flow"] * r.cfs) for x in first_flows(r.beside("Flow")) if (at := way.at(x["river"], x["reach"], x["rs"])) is not None]
    for t in road_tables.read(r.f).values():
        reach = next((k for k in way.reaches if t.name.startswith(f"{', '.join(k)} (")), None)
        here = way.at(*reach, t.rs) if reach else None
        above = np.flatnonzero(way.rs > here) if here is not None else []
        if not len(above):
            continue
        i = int(above[-1])
        first = [v for k, v in sorted(begins, reverse=True) if k >= here]
        most = max(float(np.nan_to_num(np.abs(q[:, i])).max()), first[-1] if first else 0.0)
        steps = [x for x in road_tables.wrong_steps(t.q * r.cfs, t.z * r.ft, crest=t.crest * r.ft) if x.lo < most or x.matters(most)]
        worst = max(steps, key=lambda x: (x.matters(most), x.off(most))) if steps else None
        out.append({"rs": t.rs, "s_ft": float(way.s[i]), "table_cfs": t.most * r.cfs, "flow_cfs": most, "top_ft": float(t.z[-1]) * r.ft,
                    "step": [worst.lo, worst.hi, worst.level, worst.over_ft] if worst else None, "off_ft": worst.off(most) if worst else 0.0,
                    "part": _part_of_road(lines.get(t.name), r.ft, float(top[i]), float(top[i + 1])) if i + 1 < len(top) else None,
                    "under": _under_the_pond(r, t, i, ponds) if i + 1 < len(top) else None,
                    "shut": {"table_cfs": shut[0], "crest_cfs": shut[1], "over_ft": float(top[i]) - t.crest * r.ft} if (shut := road_tables.shut_off(t, float(top[i]) / r.ft, r.ft)) else None})
    if out:
        r.c.mesh["roads"] = out


def _falls_1d(r: Reader, way: Way) -> None:
    """The steep falls of the ground above which the finite volume solver holds the water too high, see hec/falls.py. Those with a structure beside them are left out."""
    on = {j: i for i, j in enumerate(r.river.keep)}
    there = falls.measured(r.f, [j for j in falls.places(r.f, r.ft) if j in on], r.ft)
    out = [{"rs": q.rs, "s_ft": float(way.s[on[q.i]]), "drop_ft": q.drop_ft, "high_ft": q.high_ft, "covered": q.covered} for q in there if q.high_ft > road_tables.HELD_FT]
    if out:
        r.c.mesh["falls"] = out


def _sides(c: Case, joins: list[tuple[float, np.ndarray]]) -> None:
    """What the side streams have added above each place: their largest flow together, their first flow and their volume."""
    a = np.zeros((3, len(c.s)))
    for k, s in enumerate(c.s):
        q = sum((w for at, w in joins if at <= s), np.zeros(len(c.t)))
        a[:, k] = q.max(), q[0], _acft(c.t, q)
    c.along["side_peak"], c.along["side_first"], c.along["side_acft"] = a


def _lengths(r: Reader, flood: Way, keep: list[int], len_: np.ndarray, across: np.ndarray, wide: np.ndarray) -> dict:
    """The reach lengths against the drawn river line. line_ft: how long the line is. length_off: ln(reach length / distance along the line from section to section) that nine of ten sections
    reach or pass. A line drawn from section to section cuts off the loops of the stream between them, so a few lengths may well be longer than it. length_odd: [river station, reach length,
    distance] of one that is far off by itself: shorter than the straight way, or many times longer than the line although the river stations name no such loop. keep: the numbers of the flood's
    cross sections in the file. across: where a structure or a junction stands before the next section. The length there is that of the structure. wide: how wide each section is by its own stations. Where even the longest of them are drawn at
    another scale than that, the drawing is a sketch and no map (HEC's own older examples lie between 0 and 1): map_scale, and nothing to compare. Many a section is drawn shorter than it
    is, to keep clear of its neighbor. Only feet taken for meters is a mistake and no sketch. Where the lengths are those of the river's own mileage, as on the Mississippi, and the line is
    somewhat shorter, the line is drawn roughly. There each length is held against the river stations too, and line_ft is None."""
    import shapely

    def lines(name: str) -> Optional[list[np.ndarray]]:
        info, pts = r.get(f"Geometry/{name}/Polyline Info"), r.get(f"Geometry/{name}/Polyline Points")
        return None if info is None or pts is None else [pts[int(i[0]):int(i[0]) + int(i[1])].astype(float) * r.ft for i in info]

    at, rivers, cuts = r.get("Geometry/River Centerlines/Attributes"), lines("River Centerlines"), lines("Cross Sections")
    drawn = {(text(a["River Name"]), text(a["Reach Name"])): p for a, p in zip(at, rivers)} if at is not None and rivers is not None else {}
    if any(len(drawn.get(k, ())) < 2 for k in flood.reaches):
        return {"line_ft": None}
    river = shapely.LineString(np.vstack([drawn[k] for k in flood.reaches]))
    out: dict = {"line_ft": float(river.length)}
    if cuts is None or len(cuts) <= max(keep) or any(len(cuts[i]) < 2 for i in keep):
        return out
    scale = float(np.quantile([shapely.LineString(cuts[i]).length / max(w, 1e-9) for i, w in zip(keep, wide)], 0.9))
    if not 0.5 < scale < 2.0 and not 1.08 < abs(math.log(max(scale, 1e-12))) < 1.3:
        return {"line_ft": None, "map_scale": scale}
    if len(keep) < 4:
        return out
    along = _places([_crossings(river, shapely.LineString(cuts[i])) for i in keep], np.r_[0.0, np.cumsum(len_[:-1])])
    cross = shapely.get_coordinates(shapely.line_interpolate_point(river, along))
    if np.isfinite(along).all():
        out["path"], out["path_at"] = (cross / r.ft).round(1).tolist(), np.r_[0.0, np.cumsum(len_[:-1])].round(1).tolist()  # where the sections meet the river, and the feet by the reach lengths
    drawn, straight, long_ = np.diff(along), np.hypot(*np.diff(cross, axis=0).T), len_[:-1]
    ok = (drawn > 1.0) & (long_ > 0.0) & ~across
    if ok.sum() < 3 or not np.isfinite(along).all():
        return out
    out["line_ft"] = float(along[-1] - along[0])
    has, line, way = long_[ok], drawn[ok], straight[ok]
    named = np.maximum(-np.diff(flood.rs)[ok], 1e-9)
    off, by = float(np.quantile(np.log(has / line), 0.1)), float(np.median(has / named)) * named
    short = (way > 1.25 * has) & (way - has > 100.0)  # impossible
    if 0.0 < off < 0.5 and _by_mileage(has / r.ft, named):  # where the sections stand on the map is known all the same
        out["line_ft"], real = None, np.maximum(by, line)  # in OpenEAP's own models the stations are those of the stream map, and the stream can wind more than the map has it
        short &= by > 1.25 * has
        far = (has > 3.0 * real) & (has - real > 100.0)
    else:
        out["length_off"], real = off, line
        far = (has > 6.0 * max(float(np.median(has / line)), 1.0) * line) & (has - line > 100.0) & (np.abs(np.log(has / by)) > 0.2)  # very unlikely
    odd = np.where(short, way / has, np.where(far, has / real, 0.0))
    k = int(odd.argmax())
    if odd[k]:
        out["length_odd"] = [flood.called(int(np.flatnonzero(ok)[k])), round(float(has[k])), round(float(way[k] if short[k] else real[k]))]
    return out


def _by_mileage(lengths: np.ndarray, named: np.ndarray) -> bool:
    """Whether the river stations are miles, kilometers, feet or meters along the river, and the reach lengths are the distances between them."""
    x = lengths / np.maximum(named, 1e-9)
    per = float(np.median(x))
    return any(abs(per / k - 1) < 0.05 for k in (1.0, 5280.0, 1000.0, 1609.34)) and float(np.mean(np.abs(x / per - 1) < 0.2)) > 0.7


def _crossings(river, cut) -> list[float]:
    """Where along the river line a cross section meets it: several places where the river winds, none if they are far apart."""
    import shapely

    x = shapely.intersection(river, cut)
    if x.is_empty:
        a, b = shapely.get_coordinates(shapely.shortest_line(river, cut))
        return [float(river.project(shapely.Point(a)))] if np.hypot(*(a - b)) < 100.0 else []
    return sorted(float(river.project(shapely.Point(p))) for p in shapely.get_coordinates(x))


def _places(met: list[list[float]], s: np.ndarray) -> np.ndarray:
    """Where along the river line each section stands. One that meets the line several times stands where its neighbors and the reach lengths (s, added up) put it. NaN: nowhere near it."""
    sure = np.array([k for k, q in enumerate(met) if len(q) == 1], int)
    if len(sure) < 2:
        return np.array([q[0] if q else math.nan for q in met])
    at = np.array([met[k][0] for k in sure])
    pace = float(np.median(np.diff(at) / np.maximum(np.diff(s[sure]), 1e-9)))
    due = np.interp(s, s[sure], at) + pace * (np.minimum(s - s[sure[0]], 0.0) + np.maximum(s - s[sure[-1]], 0.0))
    return np.array([min(q, key=lambda x: abs(x - d)) if q else math.nan for q, d in zip(met, due)])


def wetted(g: np.ndarray, h: float) -> tuple[float, float]:
    """(area, width) of the water in a cross section at level h."""
    x, z = g[:, 0], g[:, 1]
    d0, d1, dx = np.clip(h - z[:-1], None, None), h - z[1:], np.diff(x)
    both, one = (d0 > 0) & (d1 > 0), (d0 > 0) ^ (d1 > 0)
    share = np.where(one, np.maximum(d0, d1) / np.maximum(np.abs(d0 - d1), 1e-9), 0.0)
    w = np.where(both, dx, share * dx)
    a = np.where(both, dx * (d0 + d1) / 2, share * dx * np.maximum(d0, d1) / 2)
    return float(a.sum()), float(w.sum())


def _friction(r: Reader) -> None:
    """How much less each section of a 1D finite volume run carries than HEC-RAS's table of it says, and how much higher the water stands for it."""
    at, (info, v) = getattr(r, "river", None), _tables(r, "XSEC")
    if at is None or v is None or info is None or "volume" not in (r.c.plan.get("method_1d") or ""):
        return
    info, v, cols = info[()], v[()].astype(float), _columns(v)
    tables = [friction.carried(v[int(info[i][0]):int(info[i][0]) + int(info[i][1])], cols, r.si) for i in at.keep]
    if len(tables) < 2 or any(q is None for q in tables):
        return
    tables = [(z * r.ft, a * r.cfs, b * r.cfs) for z, a, b in tables]
    r.c.along["path_high"] = friction.too_high(tables, at.top, at.peak, at.gap, at.across, bool(r.c.ends.get("normal_depth_slopes")))
    r.c.along["path_carries"] = np.array([np.interp(h, z, b) / max(np.interp(h, z, a), 1e-9) for h, (z, a, b) in zip(at.top, tables)])
    r.c.along["path_fold"] = np.array([friction.fold(z, b, h) for h, (z, a, b) in zip(at.top, tables)])
    _from_rest(r, tables)


def _from_rest(r: Reader, tables: list) -> None:
    """Where the water right below a structure loses more head than friction takes, at the highest flow there, and how much of that the solver's start from rest explains."""
    at, xs, out = r.river, r.f.get(f"{SERIES}/Cross Sections") or {}, []
    if "Flow" not in xs or "Water Surface" not in xs:
        return
    first = [(i + 1, float(at.gap[i])) for i in np.flatnonzero(at.stands)]  # the first section below each structure, and how far it is from the one above
    for i, through in [(0, at.through_dam)] * (at.through_dam > 0) + first:
        if i + 1 >= len(at.keep) or at.across[i]:  # the next stretch has a structure too
            continue
        two = [at.keep[i], at.keep[i + 1]]
        q, h = np.nan_to_num(xs["Flow"][()][:, two].astype(float)), np.nan_to_num(r.levels[:, two])
        k = int(np.abs(q[:, 0]).argmax())
        q, h = np.abs(q[k]) * r.cfs, h[k]
        flow_area = [_moving(r, at.keep[j], z) or wetted(at.geo[j], z) for j, z in zip((i, i + 1), h)]
        if min(a for a, _ in flow_area) <= 0:
            continue
        v = [x / a for x, (a, _) in zip(q, flow_area)]
        carries = [float(np.interp(z, t[0], t[2])) for z, t in zip(h, tables[i:i + 2])]
        rubs = float(at.gap[i] * (q.mean() / max(np.mean(carries), 1e-9)) ** 2)
        lost = h[0] - h[1] + (v[0] ** 2 - v[1] ** 2) / 64.4 - rubs
        out.append({"rs": at.way.sections[i][2], "s_ft": float(at.way.s[i]), "lost_ft": float(lost), "rest_ft": friction.from_rest(through, at.gap[i], v[0], r.c.plan.get("step_s") or 0.0),
                    "head_ft": v[0] ** 2 / 64.4, "across_ft": through, "on_ft": float(at.gap[i]), "deep_ft": float(h[0] - at.geo[i][:, 1].min()), "dam": bool(i == 0)})
    if out:
        r.c.mesh["from_rest"] = out


# ---- edges of the model, and HEC-RAS's own numbers


def _ends(r: Reader) -> None:
    f, c = r.f, r.c
    kinds = _kinds(r)
    slope = f.get("Event Conditions/Unsteady/Boundary Conditions/Normal Depths")
    slopes = {k: number(slope[k][()]) for k in slope or {}}
    c.ends["normal_depth_slopes"] = [v for v in slopes.values() if v is not None]
    if c.kind == "1d" and hasattr(r, "river"):  # what stands at the last section that the flood comes to. In 2D it is the line with the largest outflow
        last, given = r.river.way.sections[-1], f.get("Event Conditions/Unsteady/Boundary Conditions") or {}
        for k in (k for kind in given for k, x in given[kind].items() if tuple(text(x.attrs.get(n, "")) for n in ("River", "Reach", "RS")) == last):
            if kinds.get(k.strip()) in ("normal depth", "stage hydrograph", "rating curve"):
                c.ends["outlet"] = {"name": k.strip(), "kind": kinds[k.strip()], "type": "External"}
    name = c.mesh.get("area")
    g = (f.get(f"{SERIES}/2D Flow Areas/{name}/Boundary Conditions") if name else None) or f.get(f"{SERIES}/Boundary Conditions")
    into, out = np.zeros(len(c.t)), np.zeros(len(c.t))
    lines, joins, where = [], [], _line_places(r)
    for k in g or {}:
        x = g[k]
        if " - " in k or not hasattr(x, "shape") or x.ndim != 2 or x.shape[1] < 2:
            continue
        flow = np.nan_to_num(x[()][:, 1].astype(float)) * r.cfs
        drives = kinds.get(k.strip())
        lines.append({"name": k.strip(), "kind": drives, "peak_cfs": float(flow.max()), "acft": _acft(c.t, flow), "s_ft": where.get(k.strip())})
        if drives == "flow hydrograph":
            into += flow
            joins.append((where.get(k.strip(), 0.0), flow))
        else:
            out += flow
    if lines and c.kind == "2d":
        c.ends["lines"] = lines
    if c.kind == "2d":
        c.series["out_flow"], c.series["in_flow"] = out, into
        _sides(c, joins)


def _line_places(r: Reader) -> dict[str, float]:
    """{boundary line: feet down the water's path where it lies}."""
    from shapely.geometry import LineString, Point

    at, info, pts = (r.get(f"Geometry/Boundary Condition Lines/{k}") for k in ("Attributes", "Polyline Info", "Polyline Points"))
    way = r.c.mesh.get("path")
    if at is None or info is None or pts is None or not way or len(way) < 2:
        return {}
    way = LineString(np.array(way) * r.ft)
    return {text(a["Name"]): float(way.project(Point(*(pts[int(i[0]):int(i[0]) + int(i[1])].mean(axis=0) * r.ft)))) for a, i in zip(at, info) if int(i[1]) > 0}


def _acft(t: np.ndarray, q: np.ndarray) -> float:
    return float(np.trapezoid(q, t) * 3600 / 43560) if len(t) > 1 else 0.0


def _quality(r: Reader) -> None:
    f, c = r.f, r.c
    s = f.get("Results/Unsteady/Summary")
    if s is not None:
        lost, pct, said = map(number, volume_error(f))
        c.quality.update(volume_error_pct=pct, volume_error_acft=_scale(lost, r.acft), volume_error_hec_pct=said, ws_error_ft=_scale(number(s.attrs.get("Maximum WSEL Error")), r.ft))
        stood, came = map(number, first_water(f))
        c.quality.update(stood_acft=_scale(stood, r.acft), came_acft=_scale(came, r.acft))
    n = r.get("Results/Unsteady/Output/Output Blocks/Computation Block/2D Global/2D Iterations")
    e = r.get("Results/Unsteady/Output/Output Blocks/Computation Block/2D Global/2D Iteration Error")
    most = c.plan.get("max_iterations")
    if n is not None and n.size:
        k = n[:, 0] if n.ndim == 2 else n
        c.quality.update(steps=int(len(k)), iterations_mean=float(k.mean()), iterations_max=int(k.max()), hit_max_pct=float((k >= most).mean() * 100) if most else None)
        if e is not None:
            c.quality["iteration_error_ft"] = _scale(number(np.nanmax(np.abs(e))), r.ft)
    c.quality.update(left_row(unsolved(f, r.ft)))
    c.quality["cells"], c.messages = _worst(r, c.messages)
    buried, raised = buried_and_raised(c.messages, r.ft)
    for q in buried:
        at = r.f.get(f"Geometry/2D Flow Areas/{q['area']}/Cells Center Coordinate")
        q["at"] = [round(float(v), 1) for v in at[q["cell"]]] if at is not None and q["cell"] < len(at) else None
    c.mesh.update({k: v for k, v in (("buried", buried), ("raised", raised)) if v})
    if c.kind == "1d" and c.quality["cells"]:  # only its messages have it
        c.quality["iteration_error_ft"] = max(q["error_ft"] for q in c.quality["cells"])
    c.quality["warnings"] = sorted({x.strip()[:200] for x in c.messages.splitlines() if re.search(r"\b(warning|error|exceed|unstable|maximum number of iterations|repair|failed)\b", x, re.I) and "Volume Accounting" not in x})[:12]


CONNECTION = r"The SA 2D Connection at +(?P<where>\S[^\n]*?)\s*\n\s*has a "  # and the 2D area behind the name, after two spaces or more
BURIED = re.compile(CONNECTION + r"(?P<what>\w+) lower than the cell it is connected to[^\n]*\n(?P<rows>(?:[^\n]*\bcell elev\b[^\n]*(?:\n|$))+)")
CELL = re.compile(r"(-?[\d.]+)\s+Cell\s+(\d+)\s+cell elev:?\s+(-?[\d.]+)", re.I)
RAISED = re.compile(CONNECTION + r"weir elevation lower than the cells they are connected to\.?\s*\n[^\n]*will be raised[^\n]*\n\s*The weir was raised a maximum of:?\s*(?P<ft>[\d.]+)\s+at station:?\s*(?P<at>[\d.]+)")


def buried_and_raised(log: str, ft: float = 1.0) -> tuple[list[dict], list[dict]]:
    """What HEC-RAS writes about structures under the ground of their cells when it goes on all the same: (culverts and gates that begin under it, crests that it raised to it), each at its worst place.
    HEC-RAS 6.6 refuses the first, 6.7 and 7.0 go on."""
    buried, raised = [], []
    for m in BURIED.finditer(log):
        name, _, area = (x.strip() for x in m["where"].partition("  "))
        rows = [(float(a) * ft, float(g) * ft, int(cell)) for a, cell, g in CELL.findall(m["rows"])]
        if rows:
            level, ground, cell = max(rows, key=lambda x: x[1] - x[0])
            buried.append({"where": name, "area": area, "what": m["what"], "level_ft": round(level, 2), "ground_ft": round(ground, 2), "cell": cell})
    for m in RAISED.finditer(log):
        raised.append({"where": m["where"].partition("  ")[0].strip(), "ft": round(float(m["ft"]) * ft, 2), "at_ft": round(float(m["at"]) * ft, 1)})
    return buried, raised


def _worst(r: Reader, log: str) -> tuple[list[dict], str]:
    """(the cells or river stations that HEC-RAS names most often as the last to settle, the messages without those lines)."""
    seen: dict[tuple[str, str], list[float]] = {}
    keep = []
    for x in log.splitlines():
        m = STEP_LINE.match(x)
        if m:
            seen.setdefault((" ".join(m[1].split()), m[2]), []).append(abs(float(m[4])))
        elif not re.match(r"^\s*\d{2}\w{3}\d{4} [\d:]+\s+timestep =", x):
            keep.append(x)
    out = []
    for (area, cell), e in sorted(seen.items(), key=lambda q: -len(q[1]))[:5]:
        at = r.f.get(f"Geometry/2D Flow Areas/{area}/Cells Center Coordinate")
        here = {"at": [round(float(v), 1) for v in at[int(cell)]]} if at is not None and cell.isdigit() and int(cell) < len(at) else {}
        out.append({"area": area, "cell": cell, "steps": len(e), "off": sum(x * r.ft > UNSOLVED_FT for x in e), "error_ft": round(max(e) * r.ft, 3), **here})
    return out, "\n".join(keep)


def _since(r: Reader) -> None:
    """What was changed in the model's own files after this run. The result keeps the times, the breach, the pool and the inflows it was made with, so they
    can be held against the files beside it. For a geometry it keeps only when that was last saved."""
    f, a, plan, flow = r.f, r.f["Plan Data/Plan Information"].attrs, r.beside("Plan"), r.beside("Flow")
    ft, cfs, other = "m" if r.si else "ft", "m3/s" if r.si else "cfs", []

    def hold(what: str, was: Optional[float], now: Optional[float], unit: str = "", least: float = 1e-3, share: float = 0.005) -> None:
        if was is not None and now is not None and abs(now - was) > max(least, share * abs(was)):
            other.append(f"{what} ({was:,.6g}{unit} in the results, {now:,.6g}{unit} now)")

    ran, asks = [clock(*(text(a.get(f"Simulation {k} Time", "")) + " ").split(" ")[:2]) for k in ("Start", "End")], window(plan)
    if None not in (*ran, *asks) and any(abs((x - y).total_seconds()) > 1 for x, y in zip(ran, asks)):
        long = [(e - b).total_seconds() / 3600 for b, e in (ran, asks)]
        other.append(f"the length of the run ({long[0]:g} hours in the results, {long[1]:g} now)" if abs(long[0] - long[1]) > 0.01 else "the day or hour at which the run starts")
    hold("the computation interval", seconds(a.get("Computation Time Step Base", "")), seconds(value(plan, "Computation Interval")), " s", 1e-4)
    own, b = breaches(plan), f.get("Plan Data/Breach Data")
    if b is not None and len(own) == len(b.get("Bottom Widths", ())):
        for x, w, (left, right) in zip(own, b["Bottom Widths"][()], b["Side Slopes"][()]):
            hold("the bottom width of the breach", float(w), x.get("width_ft"), f" {ft}", 0.05)
            hold("the side slope of the breach", float(left + right) / 2, None if None in (x.get("left_slope"), x.get("right_slope")) else (x["left_slope"] + x["right_slope"]) / 2)
    begin, levels = f.get("Event Conditions/Unsteady/Initial Conditions"), start_levels(flow)
    for name, z in zip(begin["Storage Area Names"][()], begin["Storage Area Elevations"][()]) if begin is not None and "Storage Area Names" in begin else ():
        hold(f"the level that {text(name)} starts at", float(z), levels.get(text(name)), f" {ft}", 0.006, 0.0)
    drives = f.get("Event Conditions/Unsteady/Boundary Conditions") or {}
    here = {}
    for x in boundaries(flow):
        here[f"2D: {x['area']} BCLine: {x['line']}" if x["line"] else f"River: {x['river']} Reach: {x['reach']} RS: {x['rs']}"] = x
    for group in ("Normal Depths", "Flow Hydrographs", "Stage Hydrographs"):
        for name, d in (drives.get(group) or {}).items():
            x = here.get(" ".join(name.split()))
            if x is None:
                continue
            at = x["line"] or f"river station {x['rs']}"
            if group == "Normal Depths":
                hold(f"the slope at {at}", float(d[()].ravel()[0]), x["slope"], "", 1e-7)
            elif x["values"] and x["step_hr"] and not x.get("dss") and "QMult" not in flow and "Use Fixed Start Time=True" not in flow:
                t, q = d[()].astype(float).T
                now = np.interp(24 * t, np.arange(len(x["values"])) * x["step_hr"], x["values"])
                if group == "Stage Hydrographs":
                    if np.abs(now - q).max() > 0.02:
                        other.append(f"the water level at {at} (up to {q.max():.2f} {ft} in the results, {now.max():.2f} now)")
                elif np.abs(now - q).max() > max(1.0, 0.02 * np.abs(q).max()):
                    other.append(f"the flow at {at} (up to {q.max():,.0f} {cfs} in the results, {now.max():,.0f} now)" if abs(now.max() - q.max()) > max(1.0, 0.005 * q.max()) else f"the hydrograph at {at}")
    r.c.plan["changed"] = other
    r.c.plan["geometry_saved"] = _saved_again(r)


def _saved_again(r: Reader) -> Optional[str]:
    """When the geometry was saved after this run, or None. OpenEAP writes its whole model again at every start and takes the floods whose model came out the same to the last digit."""
    import h5py

    from ..hec import kept_runs

    name = text(r.f["Plan Data/Plan Information"].attrs.get("Geometry Filename", ""))
    beside = r.path.parent / f"{name}.hdf" if r.path and name else None
    if beside is None or not beside.is_file() or "Geometry" not in r.f:
        return None
    try:
        with h5py.File(beside, "r") as g:
            last = text(g["Geometry"].attrs.get("Geometry Time", "")) if "Geometry" in g else ""
    except OSError:  # open in another program
        return None
    was, now = (clock(*(x + " ").split(" ")[:2]) for x in (text(r.f["Geometry"].attrs.get("Geometry Time", "")), last))
    if not was or not now or (now - was).total_seconds() <= 2:
        return None
    seen = kept_runs.looked_at(r.path)
    return None if seen and (now - seen).total_seconds() <= 2 else f"{now:%b} {now.day}, {now.year}, {now:%H:%M}"
