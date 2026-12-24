"""Measure a finished HEC-RAS plan from the result file HEC-RAS writes (.p##.hdf), whoever made the model.

Everything comes out in feet, cubic feet per second, acre-feet and hours. What a file does not hold stays None or NaN; reading never fails
because one group is missing. A `Case` is small (some 25 places down the valley), so thousands of them can be kept to learn from.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Optional

import numpy as np

from ..hec import road_tables
from ..hec.ras_read import HYDRO, Cuts, Mesh as Cells, through_structures, volume_error
from . import friction
from .texts import boundaries, breaches, clock, first_flows, start_levels, value, window

BASE = "Results/Unsteady/Output/Output Blocks/Base Output"
SERIES = f"{BASE}/Unsteady Time Series"
PLACES = 25  # places down the valley where flow, level and size of the stream are kept
OFTEN_S = 30.0  # HEC-RAS's hydrographs at the dam can be written every few seconds; they are kept about this far apart
WET_FT = 0.1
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
    if isinstance(x, (np.integer, np.floating)):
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


def read_ras(hdf: Path) -> Case:
    """Measure one HEC-RAS plan. Raises OSError when the file cannot be opened at all."""
    import h5py

    with h5py.File(hdf, "r") as f:
        r = Reader(f, Path(hdf))
        c = r.c
        for step in (_plan, _time, _dam, _has, _reservoir, _two, _one, _ends, _friction, _quality, _since):
            try:
                step(r)
            except (KeyError, ValueError, IndexError, TypeError, AttributeError) as e:
                c.gaps.append(f"{step.__name__[1:]}: {type(e).__name__}: {e}")
    return c


def _plan(r: Reader) -> None:
    f, c = r.f, r.c
    a = f["Plan Data/Plan Information"].attrs if "Plan Data/Plan Information" in f else {}
    p = f["Plan Data/Plan Parameters"].attrs if "Plan Data/Plan Parameters" in f else {}
    res = f["Results/Unsteady"].attrs if "Results/Unsteady" in f else {}
    c.program, c.title = text(res.get("Program Version", "HEC-RAS")), text(a.get("Plan Name", ""))
    m = r.get("Results/Summary/Compute Messages (text)")
    c.messages = text(m) if m is not None else ""
    s = f["Results/Unsteady/Summary"].attrs if "Results/Unsteady/Summary" in f else {}
    said = text(s.get("Solution", ""))
    c.finished = said == "Unsteady Finished Successfully" if said else None
    eq = text(p.get("2D Equation Set", ""))
    c.plan = {"step_s": seconds(a.get("Computation Time Step Base", "")), "output_s": seconds(a.get("Base Output Interval", "")), "equation": eq.lower().replace("swe-", "full ").replace("dwe", "diffusion") or None,
              "method_1d": text(p.get("1D Methodology", "")).lower() or None, "theta": number(p.get("2D Theta")), "ws_tol_ft": number(p.get("2D Water Surface Tolerance")), "sa_tol_ft": number(p.get("1D Storage Area Elevation Tolerance")),
              "max_iterations": number(p.get("2D Maximum Iterations")), "link_iterations": number(p.get("1D-2D Maximum Iterations")), "theta_1d": number(p.get("1D Theta")),
              "friction": text(p.get("Friction Slope Average Method (XS)", "")).lower() or None, "structure_factor": number(p.get("1D-2D IS Stablity Factor")),
              "submergence": number(p.get("1D-2D Weir Flow Submergence Decay Exponent")), "ran_s": hours_of(s.get("Computation Time Total", "")), "window": text(a.get("Time Window", "")),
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
        raise KeyError("no results over time")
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


def _cells_below(g, ft: float) -> list[tuple[float, float, int]]:
    """(from, to, cell): the cells that HEC-RAS itself ties to each stretch of a connection on its lower side."""
    s = g.get("HW TW Segments")
    if s is None or not {"HW TW Station", "Tailwater Cells"} <= set(s):
        return []
    at, cells = s["HW TW Station"][()].astype(float) * ft, [text(x).split() for x in s["Tailwater Cells"][()]]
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
        raise KeyError("no dam (no connection or inline structure with results)")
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
    r.below = _cells_below(g, r.ft) if where == "connection" else []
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
            c.dam.update(bottom_width_ft=own["width_ft"], bottom_ft=own["bottom_ft"], cut_off=True)  # the run stops while the breach still grows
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
        n = r.get(f"{g}/Cells Center Manning's n")
        self.n = np.full(len(self.low), np.nan) if n is None else n.astype(float)
        self.cell_ft = float(np.sqrt(np.median(self.size[self.real & (self.size > 0)]))) if (self.real & (self.size > 0)).any() else float("nan")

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
    m = Mesh(r, name)
    c.kind = "2d"
    a = areas[name]
    wse = a["Water Surface"][()].astype("float32") * r.ft
    top = f.get(f"{BASE}/Summary Output/2D Flow Areas/{name}/Maximum Water Surface")
    top = np.fmax(top[()][0].astype(float) * r.ft if top is not None else np.nanmax(wse, axis=0), m.low)
    if "Face Flow" in a:
        q = a["Face Flow"][()].astype("float32")
        roads = f.get(f"{SERIES}/SA 2D Area Conn")
        through_structures({k: roads[k] for k in roads if k.startswith(f"{name} ")} if roads is not None else {}, q, m.fc, m.toward)
        q *= r.cfs
    elif "Face Velocity" in a:
        q = None
        c.gaps.append("two: the plan does not write the flow through the cell faces")
    else:
        q = None
    wet = m.real & (top > m.low + WET_FT)
    deep = np.where(wet, top - m.low, 0.0)
    line = _path(r, m, q, top, name)
    _at_breach(r, m, name)
    c.mesh |= {"area": name, "areas": len(names), "left_out": _left_out(r, area=name), "cells": int(m.real.sum()), "cell_ft": m.cell_ft, "smallest_cell_ft": float(np.sqrt(m.size[m.real].min())) if m.real.any() else None,
               "wet_cells": int(wet.sum()), "wet_acres": float(m.size[wet].sum() / 43560), "deepest_ft": float(deep.max()), "default_n": number(r.get("Geometry/2D Flow Areas/Attributes")[0]["Mann"]),
               "n_10": _pct(m.n[wet], 10), "n_50": _pct(m.n[wet], 50), "n_90": _pct(m.n[wet], 90), "low_ft": float(np.nanmin(m.low[m.real])), "high_ft": float(np.nanmax(m.low[m.real]))}
    _edges(r, m, top, name)
    _speeds(r, m, name, wse)
    _hollows(r, m, wet)
    import shapely

    sta = shapely.line_locate_point(line, shapely.points(m.at))
    L, gap = line.length, max(line.length / PLACES, 2 * m.cell_ft)
    # places evenly down the path, a little inside its ends
    c.s = np.linspace(min(2 * m.cell_ft, 0.1 * L), max(L - 2 * m.cell_ft, 0.9 * L), PLACES)
    # the bank of a road or another step in the ground shows on the path itself, so its cells are kept too
    _down_the_valley(r, m, q, wse, top, wet, sta, line, gap)


def _hollows(r: Reader, m: Mesh, wet: np.ndarray) -> None:
    """Ground that water can only leave by rising first. Wide hollows lie behind road banks; small deep ones are holes in the terrain data."""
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
        stats.update(hollows=int(len(ids)), small_hollows=int((small & (depth > 8)).sum()), small_hollow_ft=float(depth[small].max()) if small.any() else 0.0,
                     wide_hollow_ft=float(depth[~small].max()) if (~small).any() else 0.0)
    high = np.full(n, -np.inf)  # and ground that stands alone above everything around it
    np.maximum.at(high, a, low[b])
    np.maximum.at(high, b, low[a])
    alone = np.where(m.real & ~side, low - high, -np.inf)  # at the edge of the mesh most of the ground around a cell is not there to compare with
    alone = alone[np.isfinite(alone)]
    stats["spike_ft"] = float(max(alone.max(), 0.0)) if len(alone) else 0.0
    r.c.mesh.update(stats)


def _pct(x: np.ndarray, p: float) -> Optional[float]:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else None


def _at_breach(r: Reader, m: Mesh, area: str) -> None:
    """The lowest ground of the cells that the breach opens onto, and the lowest beside the whole dam with its place along the dam."""
    import shapely

    d, ln = r.c.dam, getattr(r, "line", None)
    at, wide = d.get("breach_center_ft"), max((d.get("set") or {}).get("width_ft") or d.get("bottom_width_ft") or 0.0, 0.0)
    if at is None:
        return
    named = [x for x in getattr(r, "below", []) if x[2] < len(m.low)] if d.get("down") in (None, area) else []
    here = [x for x in named if x[0] < at + 0.5 * max(wide, 1.0) and x[1] > at - 0.5 * max(wide, 1.0)]
    if here:
        a, b, i = min(named, key=lambda x: m.low[x[2]])
        d.update(breach_ground_ft=float(min(m.low[x[2]] for x in here)), least_ground_ft=float(m.low[i]), least_ground_at_ft=0.5 * (a + b))
        return
    if ln is None or len(ln) < 2:
        return
    line, p = shapely.LineString(ln * r.ft), shapely.points(m.at)
    a, b = m.fc.T
    k = np.unique(np.r_[a[~m.real[b]], b[~m.real[a]]])  # the cells on the edge of the mesh, which can begin some way below the dam's middle
    far, sta = shapely.distance(line, p[k]), shapely.line_locate_point(line, p[k])
    ok = m.real[k] & (sta > 0) & (sta < line.length)
    here = ok & (np.abs(sta - at) <= 0.5 * wide + 0.75 * m.cell_ft)
    if not here.any():
        return
    here &= far < far[here].min() + m.cell_ft
    ok &= far < far[here].max() + m.cell_ft
    i = int(np.where(ok, m.low[k], np.inf).argmin())
    d.update(breach_ground_ft=float(m.low[k][here].min()), least_ground_ft=float(m.low[k][i]), least_ground_at_ft=float(sta[i]))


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
        dt = r.get(f"{SERIES}/2D Flow Areas/{name}/Computations/Time Step")
        step = float(np.nanmin(dt)) if dt is not None and np.isfinite(dt).any() and np.nanmin(dt) > 0 else r.c.plan.get("step_s")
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
    way_sta = sta[r.way]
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
    c.along = x
    # the ground and the highest water along the path cell by cell: steps in them are road banks or walls
    z, h = m.low[r.way], np.fmax(top[r.way], m.low[r.way])
    k = np.linspace(0, len(z) - 1, min(len(z), 160)).astype(int)
    c.along["path_s"], c.along["path_bed"], c.along["path_top"] = way_sta[k], z[k], h[k]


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
    q, h = xs["Flow"][()].astype(float) * r.cfs, xs["Water Surface"][()].astype(float) * r.ft
    dam = c.dam.get("name", "") if c.dam.get("where") == "inline" else ""
    main = next((k for k in dict.fromkeys(river) if dam.startswith(f"{' '.join(k)} ")), None)  # the reach that the dam stands in
    dam_rs = station(dam.split()[-1]) if main else None
    main = main or max(dict.fromkeys(river), key=river.count)
    of = {reach: sorted((i for i, k in enumerate(river) if k == reach), key=lambda i: -rs[i]) for reach in dict.fromkeys(river)}
    st = r.get("Geometry/Structures/Attributes")
    joined = _next_reaches(r, main, {k: float(np.abs(q[:, i[0]]).max()) for k, i in of.items()})
    if dam_rs is not None:
        _above_the_dam(r, [i for i in of[main] if rs[i] > dam_rs])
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
    geo = [v[int(info[i][0]):int(info[i][0]) + int(info[i][1])].astype(float) * r.ft for i in keep]
    low = np.array([g[:, 1].min() for g in geo])
    between = [g[(g[:, 0] >= (number(at[i]["Left Bank"]) or 0.0) * r.ft - 0.01) & (g[:, 0] <= (number(at[i]["Right Bank"]) or 0.0) * r.ft + 0.01), 1] for i, g in zip(keep, geo)]
    top = h[:, keep].max(axis=0)
    ends = np.array([[g[0, 1], g[-1, 1]] for g in geo])
    ends[_over_the_side(r, way.sections)] = np.inf
    ends = ends.min(axis=1)
    built = np.array([x for x in (way.at(text(a["River"]), text(a["Reach"]), a["RS"]) for a in (st if st is not None else ())) if x is not None])
    across = ((built[:, None] < way.rs[:-1]) & (built[:, None] > way.rs[1:])).any(axis=0) if len(built) else np.zeros(max(len(keep) - 1, 0), bool)
    across[after - 1] = True  # a junction
    c.mesh = {"reach": " and on through ".join(", ".join(k) for k in joined), "left_out": _left_out(r, joined), "cells": len(keep), "cell_ft": float(np.median(len_[:-1])) if len(keep) > 1 else None, "longest_gap_ft": float(len_[:-1].max()) if len(keep) > 1 else None, "path_ft": float(s[-1]),
              "edge_cells": len(keep), "edge_wet": int((top > ends + 0.05).sum()), "edge_deepest_ft": float(max((top - ends).max(), 0.0)), "low_ft": float(low.min()), "high_ft": float(low.max()),
              "zero_lengths": int((np.delete(len_[:-1], after - 1) <= 0).sum()), "deepest_ft": float((top - low).max()), **_lengths(r, way, keep, len_, across, np.array([np.ptp(g[:, 0]) for g in geo]))}
    over = np.flatnonzero(top > ends + 0.05)
    c.mesh["edge_at"] = [[way.called(i), round(float(top[i] - ends[i]), 1)] for i in over[np.argsort(-(top - ends)[over])][:8]]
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
               "path_channel": np.array([g.min() if len(g) else z for g, z in zip(between, low)])}
    _losses(c, at, keep)
    r.river = SimpleNamespace(keep=keep, across=across, gap=len_, top=top, peak=np.nan_to_num(np.abs(q[:, keep])).max(axis=0))
    c.mesh.update(n_10=_pct(x["n"], 10), n_50=_pct(x["n"], 50), n_90=_pct(x["n"], 90))
    if c.dam.get("where") == "connection" and _above_the_reach(r, " ".join(main)) not in (c.dam.get("up") or "", c.dam.get("down") or ""):
        c.mesh["apart"] = True  # the dam or levee stands between two storage areas, and this river is somewhere else
    _joins_1d(r, way, {k: q[:, i[-1]] for k, i in of.items() if k not in joined})
    _roads_1d(r, way, q[:, keep])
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


def _above_the_dam(r: Reader, above: list[int]) -> None:
    """The cross sections above the dam (numbers, downstream) hold water of the reservoir too. It is added to the storage area's curve: a model made with care has taken it off there."""
    c, more = r.c, 0.0
    if not above or not c.reservoir.get("curve"):
        return
    z, v = np.array(c.reservoir["curve"], float).T
    cells, table = (r.get(f"Geometry/Cross Sections/Property Tables/Cell {k}") for k in ("Info", "Value"))
    if cells is not None and table is not None and len(cells) > max(above):  # the finite volume solver's own tables: level, volume, area
        for first, n in cells[above][:, :2]:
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


def _moving(r: Reader, i: int, h: float) -> Optional[tuple[float, float]]:
    """(area, width) of the part of section i that carries the flow at level h, without the water that only stands there: from the table HEC-RAS makes of every section."""
    info, v = (r.f.get(f"Geometry/Cross Sections/Property Tables/XSEC {k}") for k in ("Info", "Value"))
    if info is None or v is None or i >= len(info):
        return None
    cols, (first, n) = _columns(v), info[i][:2]
    if n < 2 or not {"Elevation", "Area LOB", "Area Chan", "Area ROB", "Top Width"} <= set(cols):
        return None
    t = v[int(first):int(first) + int(n)].astype(float)
    at = lambda *names: float(np.interp(h / r.ft, t[:, cols.index("Elevation")], sum(t[:, cols.index(k)] for k in names)))  # noqa: E731
    area, width = at("Area LOB", "Area Chan", "Area ROB") * r.ft**2, at("Top Width") * r.ft
    return (area, width) if area > 0 and width > 0 else None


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


def _roads_1d(r: Reader, way: Way, q: np.ndarray) -> None:
    """The bridges and culverts with the flow that came to each, held against the table HEC-RAS had made for it. q: the flows of the sections."""
    out = []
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
        steps = [x for x in road_tables.wrong_steps(t.q * r.cfs, t.z * r.ft) if x.lo < most]
        worst = max(steps, key=lambda x: (x.matters(most), x.over_ft)) if steps else None
        out.append({"rs": t.rs, "s_ft": float(way.s[i]), "table_cfs": t.most * r.cfs, "flow_cfs": most, "top_ft": float(t.z[-1]) * r.ft,
                    "step": [worst.lo, worst.hi, worst.level, worst.over_ft] if worst else None})
    if out:
        r.c.mesh["roads"] = out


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
    somewhat shorter, the line is drawn roughly and there is nothing to compare either."""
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
    off = float(np.quantile(np.log(has / line), 0.1))
    if 0.0 < off < 0.5 and _by_mileage(has / r.ft, -np.diff(flood.rs)[ok]):
        return {"line_ft": None}
    out["length_off"] = off
    short, far = (way > 1.25 * has) & (way - has > 100.0), (has > 6.0 * max(float(np.median(has / line)), 1.0) * line) & (has - line > 100.0)  # impossible, and very unlikely
    named = np.maximum(-np.diff(flood.rs)[ok], 1e-9)
    far &= np.abs(np.log(has / named / np.median(has / named))) > 0.2
    odd = np.where(short, way / has, np.where(far, has / line, 0.0))
    k = int(odd.argmax())
    if odd[k]:
        out["length_odd"] = [flood.called(int(np.flatnonzero(ok)[k])), round(float(has[k])), round(float(way[k] if short[k] else line[k]))]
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


def mean_n(g: np.ndarray, n: np.ndarray, h: float) -> float:
    """Manning's n of the wet part of a section, weighted by area."""
    mid = (g[:-1, 0] + g[1:, 0]) / 2
    d = np.clip(h - (g[:-1, 1] + g[1:, 1]) / 2, 0.0, None) * np.diff(g[:, 0])
    k = np.clip(np.searchsorted(n[:, 0], mid, side="right") - 1, 0, len(n) - 1)
    return float((n[k, 1] * d).sum() / d.sum()) if d.sum() > 0 else float("nan")


def _friction(r: Reader) -> None:
    """How much less each section of a 1D finite volume run carries than HEC-RAS's table of it says, and how much higher the water stands for it."""
    at, (info, v) = getattr(r, "river", None), (r.f.get(f"Geometry/Cross Sections/Property Tables/XSEC {k}") for k in ("Info", "Value"))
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


# ---- edges of the model, and HEC-RAS's own numbers


def _ends(r: Reader) -> None:
    f, c = r.f, r.c
    kinds = _kinds(r)
    slope = f.get("Event Conditions/Unsteady/Boundary Conditions/Normal Depths")
    slopes = {k: number(slope[k][()]) for k in slope or {}}
    c.ends["normal_depth_slopes"] = [v for v in slopes.values() if v is not None]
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
    n = r.get("Results/Unsteady/Output/Output Blocks/Computation Block/2D Global/2D Iterations")
    e = r.get("Results/Unsteady/Output/Output Blocks/Computation Block/2D Global/2D Iteration Error")
    most = c.plan.get("max_iterations")
    if n is not None and n.size:
        k = n[:, 0] if n.ndim == 2 else n
        c.quality.update(steps=int(len(k)), iterations_mean=float(k.mean()), iterations_max=int(k.max()), hit_max_pct=float((k >= most).mean() * 100) if most else None)
        if e is not None:
            c.quality["iteration_error_ft"] = _scale(number(np.nanmax(np.abs(e))), r.ft)
    c.quality["cells"], c.messages = _worst(r, c.messages)
    c.quality["warnings"] = sorted({x.strip()[:200] for x in c.messages.splitlines() if re.search(r"\b(warning|error|exceed|unstable|maximum number of iterations|repair|failed)\b", x, re.I) and "Volume Accounting" not in x})[:12]


STEP = re.compile(r"^\s*\d{2}\w{3}\d{4} [\d:]+\s+(\S.*?)\s+(?:Cell #\s+)?([\w.*]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)\s*$")


def _worst(r: Reader, log: str) -> tuple[list[dict], str]:
    """(the cells or river stations that HEC-RAS names most often as the last to settle, the messages without those lines)."""
    seen: dict[tuple[str, str], list[float]] = {}
    keep = []
    for x in log.splitlines():
        m = STEP.match(x)
        if m:
            seen.setdefault((" ".join(m[1].split()), m[2]), []).append(abs(float(m[4])))
        elif not re.match(r"^\s*\d{2}\w{3}\d{4} [\d:]+\s+timestep =", x):
            keep.append(x)
    out = []
    for (area, cell), e in sorted(seen.items(), key=lambda q: -len(q[1]))[:5]:
        at = r.f.get(f"Geometry/2D Flow Areas/{area}/Cells Center Coordinate")
        here = {"at": [round(float(v), 1) for v in at[int(cell)]]} if at is not None and cell.isdigit() and int(cell) < len(at) else {}
        out.append({"area": area, "cell": cell, "steps": len(e), "error_ft": round(max(e) * r.ft, 3), **here})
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
    for group in ("Normal Depths", "Flow Hydrographs"):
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
                if np.abs(now - q).max() > max(1.0, 0.02 * np.abs(q).max()):
                    other.append(f"the flow at {at} (up to {q.max():,.0f} {cfs} in the results, {now.max():,.0f} now)" if abs(now.max() - q.max()) > max(1.0, 0.005 * q.max()) else f"the hydrograph at {at}")
    r.c.plan["changed"] = other
    r.c.plan["geometry_saved"] = _saved_again(r)


def _saved_again(r: Reader) -> Optional[str]:
    """When the geometry was saved after this run, or None."""
    import h5py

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
    return f"{now:%b} {now.day}, {now.year}, {now:%H:%M}" if was and now and (now - was).total_seconds() > 2 else None
