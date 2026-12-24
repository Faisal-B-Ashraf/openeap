"""Read HEC-RAS's own text files, the plan (.p##) and the unsteady flow (.u##), as far as the checks and the fixes need them."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np

SERIES = {"Flow Hydrograph": "flow", "Lateral Inflow Hydrograph": "lateral", "Uniform Lateral Inflow Hydrograph": "uniform", "Stage Hydrograph": "stage", "Rating Curve": "rating"}


def hours(interval: str) -> Optional[float]:
    m = re.match(r"\s*([\d.]+)\s*(SEC|MIN|HOUR|DAY|WEEK)", interval.upper())
    return float(m[1]) * {"SEC": 1 / 3600, "MIN": 1 / 60, "HOUR": 1.0, "DAY": 24.0, "WEEK": 168.0}[m[2]] if m else None


def _numbers(lines: list[str], i: int, n: int) -> tuple[list[float], int]:
    """n numbers in columns of eight from line i on; (numbers, first line after them)."""
    out: list[float] = []
    while len(out) < n and i < len(lines):
        x = lines[i].rstrip("\r\n")
        row = [x[k:k + 8].strip() for k in range(0, len(x), 8)]
        if any(v and not re.match(r"^-?[\d.]+(E[+-]?\d+)?$", v, re.I) for v in row):
            break
        out += [float(v) if v else np.nan for v in row][: n - len(out)]
        i += 1
    return out, i


def boundaries(text: str) -> list[dict[str, Any]]:
    """What drives a flow file: one entry per boundary with river, reach, rs, area (storage or 2D), line, kind, step_hr, values, slope."""
    lines, out, i = text.splitlines(), [], 0
    here: dict[str, Any] = {}
    while i < len(lines):
        key, _, val = lines[i].partition("=")
        key, i = key.strip(), i + 1
        if key == "Boundary Location":
            f = [x.strip() for x in val.split(",")] + [""] * 9
            here = {"river": f[0], "reach": f[1], "rs": f[2], "to_rs": f[3], "structure": f[4], "area": f[5] or f[6], "line": f[7], "kind": None, "step_hr": None, "values": None, "slope": None, "dss": False}
            out.append(here)
        elif not here:
            continue
        elif key == "Interval":
            here["step_hr"] = hours(val)
        elif key in SERIES:
            n = int(re.sub(r"\D", "", val) or 0)
            here["kind"] = SERIES[key]
            here["values"], i = _numbers(lines, i, 2 * n if key == "Rating Curve" else n)
        elif key == "Friction Slope":
            here["kind"], here["slope"] = "normal depth", float(val.split(",")[0] or 0) or None
        elif key == "Use DSS":
            here["dss"] = val.strip().lower() == "true"
    return out


def first_flows(text: str) -> list[dict[str, Any]]:
    """The flows a 1D run starts with: river, reach, rs and flow of each place where the flow file names one."""
    out = []
    for x in text.splitlines():
        f = [v.strip() for v in x.partition("=")[2].split(",")]
        if x.startswith("Initial Flow Loc") and len(f) > 3 and re.match(r"^-?[\d.]+$", f[3]):
            out.append({"river": f[0], "reach": f[1], "rs": f[2], "flow": float(f[3])})
    return out


def breaches(text: str) -> list[dict[str, Any]]:
    """The breaches of a plan file that are switched on."""
    out: list[dict[str, Any]] = []
    num = lambda x: float(x) if re.match(r"^-?[\d.]+(E[+-]?\d+)?$", x.strip(), re.I) else None  # noqa: E731
    lines = text.splitlines()
    for i, x in enumerate(lines):
        key, _, val = x.partition("=")
        f = [v.strip() for v in val.split(",")] + [""] * 12
        if key == "Breach Loc":
            out.append({"river": f[0], "reach": f[1], "rs": f[2], "on": f[3].lower() == "true", "name": f[4]})
        elif key == "Breach Method" and out:
            out[-1]["method"] = {"1": "simplified", "2": "dlbreach"}.get(val.strip(), "own values")
        elif key == "Breach Geom" and out:
            out[-1].update(center_ft=num(f[0]), width_ft=num(f[1]), bottom_ft=num(f[2]), left_slope=num(f[3]), right_slope=num(f[4]), piping=f[5].lower() == "true", piping_coef=num(f[6]), piping_ft=num(f[7]),
                           hours=num(f[8]), weir_coef=num(f[9]))
        elif key == "Breach Start" and out:
            out[-1].update(at_level=f[0].lower() == "true", trigger_ft=num(f[1]))
        elif key == "Breach Progression" and out and (n := int(re.sub(r"\D", "", val) or 0)) > 1:
            p, _ = _numbers(lines, i + 1, 2 * n)
            if len(p) == 2 * n and None not in p:
                out[-1]["progress"] = [[p[k], p[k + 1]] for k in range(0, 2 * n, 2)]  # share of the time, share of the breach
    return [b for b in out if b["on"]]


def value(text: str, key: str) -> Optional[str]:
    """The last value a key has in the file, or None."""
    m = re.findall(rf"^{re.escape(key)}=(.*)$", text, re.M)
    return m[-1].strip() if m else None


def clock(day: str, at: str) -> Optional[datetime]:
    """HEC's day and time of day: 01JAN2030 and 2400, or 01Jan2030 and 00:20:00."""
    n = at.replace(":", "").strip().ljust(6, "0")
    try:
        return datetime.strptime(day.strip().title(), "%d%b%Y") + timedelta(hours=int(n[:2]), minutes=int(n[2:4]), seconds=int(n[4:6]))
    except ValueError:
        return None


def window(text: str) -> tuple[Optional[datetime], Optional[datetime]]:
    """From when to when a plan runs."""
    f = (value(text, "Simulation Date") or "").split(",") + [""] * 4
    return clock(f[0], f[1]), clock(f[2], f[3])


def start_levels(text: str) -> dict[str, float]:
    """The water levels that the storage areas of a flow file start with."""
    return {m[1].strip(): float(m[2]) for m in re.finditer(r"^Initial Storage Elev=([^,]*),\s*(-?[\d.]+)", text, re.M)}
