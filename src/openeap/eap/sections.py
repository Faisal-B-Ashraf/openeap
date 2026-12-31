"""Cross sections on the inundation maps: a line across the flood at river miles down the valley, with the arrival and peak times, the
highest water and the flow of each breach beside it, from the HEC-RAS results. Regulators ask for these on the maps (MDE's EAP
instructions, Step 2b; FEMA P-946, Section 11.3), so that a place between two labeled crossings can be read too."""

from __future__ import annotations

from typing import Optional

import matplotlib.patheffects as pe
import numpy as np

from ..hec.road_report import WET_FT
from ..research.downstream import VALLEY_HALF_FT, Frame, _stations, project

REACH_FT = 8000.0  # half the longest section drawn
DRY_FT = 400.0  # a section goes on over dry ground up to this wide, such as a road bank, when the flood is on both sides of it
TURNS, MUCH_SHORTER = (10, -10, 20, -20, 30, -30, 40, -40), 2 / 3  # a section turned by so many degrees from square is taken where it is no longer than this share of the square one
CHAR_W, LINE_H, TYPE_PT = 0.0523, 0.107, 6.3  # a monospaced character and a line, in inches of paper
APART_IN = 9.0  # one section for about this much river on the paper


def creeping(results, sid: str, row: dict) -> bool:
    """The failure raises the water there by less than 1 ft, and it still crept up when the run ended: a flat valley that a stream's everyday water fills. The hour of its highest water is only the end of the run."""
    s = ((getattr(results, "meta", None) or {}).get("summary") or {}).get(sid)
    if "no_breach" in sid or not isinstance(s, dict) or not s.get("hours") or row.get("arrival_hr") is not None or row.get("peak_hr") is None:
        return False
    return float(row["peak_hr"]) >= float(s["hours"]) - float(s.get("breach_start_hr") or 0.0) - 0.1


def collect(results, scenarios: list[str], offset: Optional[float]) -> list[dict]:
    """One record per river mile: {river_mile, datum, cases: {scenario: values}}. Elevations in NAVD88 when its offset is known."""
    intact = {round(r["river_mile"], 2): r for r in results.scenarios.get("sdf_no_breach", [])}
    out: dict[float, dict] = {}
    for sid in scenarios:
        for r in results.scenarios.get(sid, []):
            rm = round(r["river_mile"], 2)
            c = {k: r.get(k) for k in ("max_depth_ft", "arrival_hr", "peak_hr", "peak_flow_cfs", "duration_hr")}
            if creeping(results, sid, c):
                c["peak_hr"] = None
            top = r.get("peak_wse_ft")
            c["peak_wse_ft"] = None if top is None else round(top + (offset or 0.0), 1)
            same = intact.get(rm)
            if sid == "sdf" and same and top is not None and same.get("peak_wse_ft") is not None:
                c["rise_ft"] = round(top - same["peak_wse_ft"], 1)
            if c["max_depth_ft"] is not None and c["max_depth_ft"] <= WET_FT:  # the flood does not get there: the time of its highest water and the level are those of the bare ground
                c |= {"max_depth_ft": 0.0, "arrival_hr": None, "peak_hr": None, "peak_wse_ft": None, "rise_ft": None, "duration_hr": None}
            out.setdefault(rm, {"river_mile": rm, "datum": "NAVD88" if offset is not None else "project datum", "cases": {}})["cases"][sid] = c
    return [out[k] for k in sorted(out)]


def rows(sec: dict, names: dict[str, str]) -> list[list[str]]:
    """The label as rows of cells, the first one the heading."""
    from .sheets import hmm

    use = [s for s in names if s in sec["cases"]]
    num = lambda f: lambda v: "-" if v is None else f.format(v)  # noqa: E731
    lines = [("Arrival, h:mm", "arrival_hr", hmm), ("Peak, h:mm", "peak_hr", hmm), ("Highest water, ft", "peak_wse_ft", num("{:.1f}")),
             ("Depth, ft", "max_depth_ft", lambda v: "-" if v is None else f"{v:.1f}" if v else "dry"), ("Above dam intact, ft", "rise_ft", num("{:.1f}")),
             ("Peak flow, cfs", "peak_flow_cfs", num("{:,.0f}")), ("Hours 1 ft up", "duration_hr", num("{:.1f}"))]
    out = [[f"RIVER MILE {sec['river_mile']:g}", *[names[s] for s in use]]]
    for title, key, show in lines:
        got = [sec["cases"][s].get(key) for s in use]
        if any(v is not None for v in got):
            out.append([title, *[show(v) for v in got]])
    return out


def text(cells: list[list[str]]) -> str:
    w = [max(len(r[k]) for r in cells) for k in range(len(cells[0]))]
    return "\n".join(r[0].ljust(w[0]) + "".join("  " + c.rjust(w[k + 1]) for k, c in enumerate(r[1:])) for r in cells)


def across(s: float, line: np.ndarray, sta: np.ndarray, flood) -> Optional[np.ndarray]:
    """The section at a distance down the river, from one side of the flood to the other: square to the valley, or turned a little where that makes it much shorter. In a bend in West Virginia the square line ran half a mile down the
    next stretch of the valley, as if its level held there, too."""
    at = lambda v: np.array([np.interp(v, sta, line[:, 0]), np.interp(v, sta, line[:, 1])])  # noqa: E731
    p, d = at(s), at(min(s + VALLEY_HALF_FT, sta[-1])) - at(max(s - VALLEY_HALF_FT, 0.0))
    if not np.hypot(*d):
        return None
    n = np.array([-d[1], d[0]]) / np.hypot(*d)
    square = _cut(p, n, flood)
    if square is None:
        return None
    above, below = _goes_on(s, line, sta, flood)
    turned = [q for a in np.radians(TURNS) if (q := _cut(p, np.array([n[0] * np.cos(a) - n[1] * np.sin(a), n[0] * np.sin(a) + n[1] * np.cos(a)]), flood)) is not None]
    down = lambda q: (q - p) @ d / np.hypot(*d)  # noqa: E731 (how far down the valley its two ends lie)
    turned = [q for q in turned if down(q).max() <= below / 2 and -down(q).min() <= above / 2]  # else it can leave the flood where the model ends or at the dam, and would be short for that
    long = lambda q: float(np.hypot(*(q[0] - q[1])))  # noqa: E731
    best = min(turned, key=long, default=square)
    return best if long(best) < MUCH_SHORTER * long(square) else square


def _goes_on(s: float, line: np.ndarray, sta: np.ndarray, flood) -> tuple[float, float]:
    """How far the flood goes on along the river, up from a place and down from it."""
    import shapely

    at = np.arange(0.0, sta[-1] + 1.0, 100.0)
    shapely.prepare(flood)
    wet = at[shapely.contains_xy(flood, np.interp(at, sta, line[:, 0]), np.interp(at, sta, line[:, 1]))]
    return (s - wet[0], wet[-1] - s) if len(wet) else (0.0, 0.0)


def _cut(p: np.ndarray, n: np.ndarray, flood) -> Optional[np.ndarray]:
    """The line through a point of the river in one direction, as far as the flood reaches along it on both sides."""
    import shapely
    from shapely.geometry import LineString, Point

    cut = shapely.intersection(LineString([p + REACH_FT * n, p - REACH_FT * n]), flood)
    parts = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "LineString" and g.length > 0]
    if not parts:
        return None
    best = min(parts, key=lambda g: (g.distance(Point(p)), -g.length))
    if best.distance(Point(p)) >= 500:
        return None
    along = lambda g: sorted(float((np.asarray(q) - p) @ n) for q in np.asarray(g.coords)[[0, -1]])  # noqa: E731
    lo, hi = along(best)
    spans = sorted(map(along, parts))
    for a, b in spans:
        if a > hi and a - hi <= DRY_FT:
            hi = b
    for a, b in reversed(spans):
        if b < lo and lo - b <= DRY_FT:
            lo = a
    return np.array([p + hi * n, p + lo * n])


def _hits(a: tuple, b: tuple) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def lines(sections: list[dict], river: list, flood, names: dict[str, str], dam: tuple[float, float]) -> list[dict]:
    """The sections as GIS features (lon, lat), with every value of each breach."""
    fr = Frame(*dam)
    xy, geom = fr.xy(river), _local(flood, fr)
    if len(xy) < 2:
        return []
    sta = _stations(xy)
    s0 = float(project(fr.xy([dam]), xy, sta)[0][0])
    out = []
    for sec in sections:
        seg = across(s0 + 5280.0 * sec["river_mile"], xy, sta, geom) if sec["river_mile"] > 0 else None
        if seg is None:
            continue
        props = {"river_mile": sec["river_mile"], "elevations": sec["datum"]}
        for sid in names:
            props.update({f"{k}_{sid}": v for k, v in sec["cases"].get(sid, {}).items() if v is not None})
        out.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": np.round(fr.lonlat(seg), 6).tolist()}, "properties": props})
    return out


def _local(flood, fr: Frame):
    import shapely

    g = shapely.transform(flood, fr.xy)
    return g if g.is_valid else g.buffer(0)


def draw(ax, sheet, fr: Frame, sections: list[dict], names: dict[str, str], river: np.ndarray, sta: np.ndarray, s0: float, flood,
         placed: list[tuple], points: np.ndarray, homes: list[tuple], match_lines: list) -> list[float]:
    """Draw one to three sections on a detail sheet, each with its label in a clear place. Adds the labels to `placed` and returns the river
    miles drawn."""
    from shapely.geometry import LineString, box

    u = float(sheet.scale)
    gw, gh = sheet.ground_ft
    page = box(-gw / 2, -gh / 2, gw / 2, gh / 2)
    here = []
    for sec in sections:
        s = s0 + 5280.0 * sec["river_mile"]
        p = np.array([np.interp(s, sta, river[:, 0]), np.interp(s, sta, river[:, 1])])
        if sec["river_mile"] > 0 and sheet.rm_from <= sec["river_mile"] <= sheet.rm_to and abs(p[0]) < gw / 2 - 0.4 * u and abs(p[1]) < gh / 2 - 0.4 * u:
            here.append((sec, s))
    if not here:
        return []
    geom = _local(flood, fr)
    dots = [(x - 0.07 * u, y - 0.07 * u, x + 0.07 * u, y + 0.07 * u) for x, y in points]
    first, last = here[0][0]["river_mile"], here[-1][0]["river_mile"]
    n = int(np.clip(round((last - first) * 5280.0 / u / APART_IN), 1, 3))
    span = max((last - first) / n, 1e-6)
    drawn: list[float] = []
    for k in range(n):
        want, best = first + (k + 0.5) * span, None
        for sec, s in here:
            rm = sec["river_mile"]
            if rm in drawn or abs(rm - want) > max(0.51 * span, 0.13):
                continue
            seg = across(s, river, sta, geom)
            seg = LineString(seg).intersection(page) if seg is not None else None
            if seg is None or seg.is_empty or seg.geom_type != "LineString":
                continue
            ends = np.asarray(seg.coords)[[0, -1]]
            label = text(rows(sec, names))
            split = label.split("\n")
            w, h = (len(split[0]) * CHAR_W + 0.12) * u, (len(split) * LINE_H + 0.1) * u
            round_mile = 0.0 if abs(rm - round(rm)) < 0.011 else 0.15 if abs(2 * rm - round(2 * rm)) < 0.021 else 0.3
            for e, o in (ends, ends[::-1]):
                out = (e - o) / max(np.hypot(*(e - o)), 1e-9)
                side = np.array([-out[1], out[0]])
                for way, extra in ((1.0, 0.0), (-1.0, 0.5)):  # past the end of the line, else inside it
                    for shift in (0.0, 0.7, -0.7):
                        half = 0.5 * (w * abs(out[0]) + h * abs(out[1]))
                        c = e + way * (0.08 * u + half) * out + shift * 0.5 * (w * abs(side[0]) + h * abs(side[1])) * side
                        r = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
                        if r[0] < -gw / 2 + 0.05 * u or r[2] > gw / 2 - 0.05 * u or r[1] < -gh / 2 + 0.05 * u or r[3] > gh / 2 - 0.05 * u:
                            continue
                        if any(_hits(r, q) for q in placed) or any(_hits(r, q) for q in dots) or any(box(*r).intersects(m) for m in match_lines):
                            continue
                        cost = abs(rm - want) / span + round_mile + extra + 0.1 * abs(shift) + 0.04 * sum(_hits(r, q) for q in homes)
                        if best is None or cost < best[0]:
                            best = (cost, rm, ends, r, label)
        if best is None:
            continue
        _, rm, ends, r, label = best
        drawn.append(rm)
        placed.append(r)
        ax.plot(ends[:, 0], ends[:, 1], color="black", lw=1.3, zorder=5.5, solid_capstyle="butt",
                path_effects=[pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
        ax.text((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, label, family="monospace", fontsize=TYPE_PT, ha="center", va="center", linespacing=1.18, zorder=7.5,
                bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="black", lw=0.7, alpha=0.93))
    return sorted(drawn)


__all__ = ["collect", "rows", "text", "across", "lines", "draw"]
