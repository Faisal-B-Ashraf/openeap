"""EAP inundation map sheets on aerial imagery: an index sheet of the whole reach, then detail sheets down
the river, each at its own standard engineering scale.

How a detail sheet's scale is chosen. Sheets are laid down the flow path from the dam. For each sheet
OpenEAP tries the standard scales from the most zoomed in (1 in = 100 ft) outward, in both orientations,
and finds how much river each one can hold: the stretch of river whose flood (the HEC-RAS boundary, or the
screening corridor before there are results) fits the map frame with a margin. It takes the most
zoomed-in scale that holds at least `min_cover_ft` of river (a mile by default, so a 15-mile reach is not
a hundred sheets) and has no more than `label_limit` labeled places. Where a stretch is busier than that
(a town), it zooms in further until the labels fit, and so it does for more than `home_limit` numbered
properties. Each sheet then shows only what the sheets before it
do not, so neighbouring sheets overlap by a thin strip (`overlap_in`, half an inch on paper) that carries
the match line. The engineer can fix any stretch's scale in project.yaml (`mapping.overrides`).

Every sheet is north up at an exact scale: the frame is W inches wide on paper and W x scale feet on the
ground, so the printed scale bar and "1 in = X ft" are true on an 11 x 17 print.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

from ..research.downstream import Frame, _stations, project as project_to_line
from .impacts import STATUS_COLOR, STATUS_LABEL, Impacts

SCALES = [100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000, 8000, 10000, 20000, 40000]
PAGE = {"landscape": (17.0, 11.0), "portrait": (11.0, 17.0)}
MARGIN, TITLE_H = 0.4, 1.75
DPI = 150


def frame_in(orient: str) -> tuple[float, float, float, float]:
    """Map frame on the page (left, bottom, width, height) in inches."""
    pw, ph = PAGE[orient]
    bottom = MARGIN + TITLE_H
    return MARGIN, bottom, pw - 2 * MARGIN, ph - bottom - MARGIN


@dataclass
class Settings:
    min_cover_ft: float = 5280.0
    label_limit: int = 18
    home_limit: int = 120  # numbered properties
    max_detail_scale: int = 2000
    overlap_in: float = 0.5  # how far, on paper, each sheet runs onto the next: a thin strip for the match line
    margin_frac: float = 0.06
    overrides: list[dict] = field(default_factory=list)  # {from_rm, to_rm, scale}

    @classmethod
    def from_project(cls, project) -> "Settings":
        m = getattr(project, "mapping", None)
        if m is None:
            return cls()
        return cls(min_cover_ft=m.min_cover_ft, label_limit=m.label_limit, home_limit=m.home_limit,
                   max_detail_scale=m.max_detail_scale,
                   overrides=[o.model_dump() for o in m.overrides])


@dataclass
class Sheet:
    number: int
    kind: str  # index | detail
    scale: int  # feet per inch
    orient: str
    center: tuple[float, float]  # lon, lat
    rm_from: float = 0.0
    rm_to: float = 0.0
    labels: int = 0
    why: str = ""
    access: bool = False  # homes that lose their road, outside the sheets of the flood
    moved: bool = False  # pulled away from a neighbour
    start: float = 0.0  # the station along the river it was started at (ft)

    @property
    def miles(self) -> str:
        return f"{self.rm_from:g} to {self.rm_to:g}" if self.rm_from != self.rm_to else f"{self.rm_from:g}"

    @property
    def ground_ft(self) -> tuple[float, float]:
        _, _, w, h = frame_in(self.orient)
        return w * self.scale, h * self.scale

    def bbox(self) -> tuple[float, float, float, float]:
        """lon/lat box of the frame."""
        fr = Frame(*self.center)
        w, h = self.ground_ft
        (x0, y0), (x1, y1) = fr.lonlat([[-w / 2, -h / 2], [w / 2, h / 2]])
        return float(x0), float(y0), float(x1), float(y1)

    def imagery_request(self) -> tuple[tuple, int, int]:
        """(lon/lat box, width px, height px) of the imagery this sheet is drawn on."""
        _, _, w, h = frame_in(self.orient)
        return self.bbox(), int(w * DPI), int(h * DPI)

    def corners(self) -> list[list[float]]:
        x0, y0, x1, y1 = self.bbox()
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


# ------------------------------------------------------------------ planning

def _step_out(scale: int) -> int:
    """The next standard scale out (less zoomed in)."""
    bigger = [x for x in SCALES if x > scale]
    return bigger[0] if bigger else scale


def _flood_union(floods: list, fr: Frame):
    """The flood polygons as one shape in the local plane, or None."""
    import shapely
    from shapely.geometry import shape
    from shapely.ops import unary_union

    parts = []
    for g in floods:
        geom = shape(g) if isinstance(g, dict) else g
        parts.append(shapely.transform(geom, lambda a: fr.xy(a)).buffer(0))
    return unary_union(parts) if parts else None


def _flood_points(floods: list, fr: Frame, step_ft: float = 100.0) -> np.ndarray:
    """Vertices of the flood polygons in the local plane, densified so a long straight edge counts everywhere."""
    import shapely
    from shapely.geometry import shape

    pts = []
    for g in floods:
        geom = shape(g) if isinstance(g, dict) else g
        geom = shapely.transform(geom, lambda a: fr.xy(a))
        geom = shapely.segmentize(geom, step_ft)
        for part in getattr(geom, "geoms", [geom]):
            pts.append(np.asarray(part.exterior.coords))
    return np.vstack(pts) if pts else np.zeros((0, 2))


MAX_OVERLAP = 0.3  # share of the smaller page two sheets may have in common before the plan is changed
MIN_CUT_OFF = 3  # this many cut-off homes close together, on no sheet of the flood, get one of their own


def _frame_box(o: Sheet, fr: Frame) -> tuple[float, float, float, float]:
    (x, y), (w, h) = fr.xy([o.center])[0], o.ground_ft
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def _share(a: tuple, b: tuple) -> float:
    """What two frames have in common, as a share of the smaller one."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


CLOSER = 1.5  # a sheet finer than another one by more than this shows more of the ground that both have


def _close_up(o: Sheet, x: Sheet, fr: Frame) -> bool:
    """The sheet o lies inside x, or nearly, and is much finer. Below a dam in a narrow valley that opens into a wide one, x can cover the first miles once more: they need the close-up all the same."""
    return x.scale > CLOSER * o.scale and _share(_frame_box(o, fr), _frame_box(x, fr)) > 0.8


def _flood_grid(area) -> np.ndarray:
    """Points spread evenly over the flood (at most a few thousand): with its outline, what the sheets have to show."""
    import shapely

    if area is None or area.is_empty:
        return np.zeros((0, 2))
    step = max(200.0, math.sqrt(area.area / 4000.0))
    x0, y0, x1, y1 = area.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    shapely.prepare(area)
    k = shapely.contains_xy(area, gx.ravel(), gy.ravel())
    return np.column_stack([gx.ravel()[k], gy.ravel()[k]])


def _spread(sheets: list[Sheet], fr: Frame, pts: np.ndarray, lab: np.ndarray, hom: np.ndarray, st: Settings) -> None:
    """Move (or zoom in) the sheets that lie largely over another one, so that they share as little as they can. What
    only this sheet shows stays on it, with the strip for the match line; nothing falls off the set."""

    def within(f, q=pts):
        return (q[:, 0] >= f[0]) & (q[:, 0] <= f[2]) & (q[:, 1] >= f[1]) & (q[:, 1] <= f[3])

    for _ in range(3):
        changed = False
        for o in sorted(sheets, key=lambda q: -q.scale):  # the coarsest first: it has the most room to give
            f, beside = _frame_box(o, fr), [x for x in sheets if x is not o and not _close_up(o, x, fr)]
            rest = [_frame_box(x, fr) for x in beside]
            now = max((_share(f, r) for r in rest), default=0.0)
            if now <= 0.2:
                continue
            next_to = [r for x, r in zip(beside, rest) if abs(x.number - o.number) == 1 and _share(f, r) > 0]  # it stays joined to these
            others = np.zeros(len(pts), bool)
            for r in rest:
                others |= within(r)
            need = pts[within(f) & ~others]
            if not len(need):  # the others show all of it
                sheets.remove(o)
                changed = True
                break
            lo, hi = need.min(axis=0), need.max(axis=0)
            n0, m0 = int(within(f, lab).sum()) if len(lab) else 0, int(within(f, hom).sum()) if len(hom) else 0
            best = (now - 0.05, None)
            fixed = "project.yaml" in o.why
            for sc in [x for x in SCALES if x == o.scale or (200 <= x < o.scale and not fixed)][::-1]:
                for orient in ("portrait", "landscape"):
                    _, _, wi, hi_ = frame_in(orient)
                    hw, hh, pad = wi * sc / 2, hi_ * sc / 2, st.overlap_in * sc
                    ax_, bx_, ay_, by_ = hi[0] + pad - hw, lo[0] - pad + hw, hi[1] + pad - hh, lo[1] - pad + hh
                    if ax_ > bx_ or ay_ > by_:
                        continue
                    for x in np.linspace(ax_, bx_, 7):
                        for y in np.linspace(ay_, by_, 7):
                            g = (x - hw, y - hh, x + hw, y + hh)
                            v = max(_share(g, r) for r in rest) + (0.03 if sc != o.scale else 0.0)
                            if v >= best[0] or not all(_share(g, r) > 0 for r in next_to):
                                continue
                            if len(lab) and within(g, lab).sum() > max(n0, st.label_limit):
                                continue
                            if len(hom) and within(g, hom).sum() > max(m0, st.home_limit):
                                continue
                            best = (v, (sc, orient, float(x), float(y)))
            if best[1]:
                o.scale, o.orient, x, y = best[1]
                lon, lat = fr.lonlat([[x, y]])[0]
                o.center, o.moved, changed = (float(lon), float(lat)), True, True
        if not changed:
            break
    for k, o in enumerate(sheets, 1):
        o.number = k


def _absorb(sheets: list[Sheet], fr: Frame, pts: np.ndarray, lab: np.ndarray, hom: np.ndarray, st: Settings) -> None:
    """Leave out a sheet whose own part of the flood, such as the tip of a side valley, fits on another one when that one
    moves over a little. For a sheet with next to nothing of its own, the other one may also zoom out by one step."""

    def within(f, q=pts):
        return (q[:, 0] >= f[0]) & (q[:, 0] <= f[2]) & (q[:, 1] >= f[1]) & (q[:, 1] <= f[3])

    def taken_over(i: int) -> bool:
        gone, rest_of = sheets[i], np.delete(np.arange(len(sheets)), i)
        near = sorted(rest_of, key=lambda j: np.hypot(f[j][0] + f[j][2] - f[i][0] - f[i][2], f[j][1] + f[j][3] - f[i][1] - f[i][3]))
        for step in ((False, True) if own[i] < 0.15 * np.median(own) else (False,)):
            for j in near[:3]:
                o = sheets[j]
                if over[i][j]:
                    continue
                if step and ("project.yaml" in o.why or _step_out(o.scale) == o.scale):
                    continue
                sc = _step_out(o.scale) if step else o.scale
                half, pad = np.array(o.ground_ft) / 2 * sc / o.scale, st.overlap_in * sc
                mid = np.array([(f[j][0] + f[j][2]) / 2, (f[j][1] + f[j][3]) / 2])
                need = pts[(on[i] | on[j]) & ~on[[k for k in rest_of if k != j and not over[i][k]]].any(axis=0)]
                if len(need):
                    lo, hi = need.max(axis=0) + pad - half, need.min(axis=0) - pad + half
                    if (lo > hi).any():
                        continue
                    mid = np.clip(mid, lo, hi)
                g = (*(mid - half), *(mid + half))
                rest = [f[k] for k in rest_of if k != j]
                if max((_share(g, r) for r in rest), default=0.0) > max(max((_share(f[j], r) for r in rest), default=0.0), 0.3):
                    continue
                if any(len(q) and within(g, q).sum() > max(within(f[j], q).sum(), most)
                       for q, most in ((lab, st.label_limit), (hom, st.home_limit))):
                    continue
                lon, lat = fr.lonlat([mid])[0]
                o.center, o.scale, o.moved = (float(lon), float(lat)), sc, True
                sheets.remove(gone)
                return True
        return False

    while len(sheets) > 1:
        f = [_frame_box(o, fr) for o in sheets]
        on = np.array([within(b) for b in f])
        over = [[x is not o and _close_up(o, x, fr) for x in sheets] for o in sheets]  # over[i][j]: i is a close-up inside j
        own = np.array([(on[i] & ~on[[k for k in range(len(f)) if k != i and not over[i][k]]].any(axis=0)).sum() for i in range(len(f))])
        if not any(taken_over(int(i)) for i in np.argsort(own) if "project.yaml" not in sheets[i].why):
            break
    for k, o in enumerate(sheets, 1):
        o.number = k


def _tighten(sheets: list[Sheet], fr: Frame, pts: np.ndarray, st: Settings) -> None:
    """Zoom in the sheets that are mostly empty: what no other sheet shows, with the strip for the match lines, fits at a finer scale."""
    for o in sorted(sheets, key=lambda q: -q.scale):
        if "project.yaml" in o.why:
            continue
        f, others = _frame_box(o, fr), [x for x in sheets if x is not o and not _close_up(o, x, fr)]
        rest = [_frame_box(x, fr) for x in others]
        on = lambda b: (pts[:, 0] >= b[0]) & (pts[:, 0] <= b[2]) & (pts[:, 1] >= b[1]) & (pts[:, 1] <= b[3])  # noqa: E731
        need = pts[on(f) & ~np.any([on(r) for r in rest], axis=0)] if rest else pts[on(f)]
        if not len(need):
            continue
        lo, hi = need.min(axis=0), need.max(axis=0)
        next_to = [r for x, r in zip(others, rest) if abs(x.number - o.number) == 1 and _share(f, r) > 0]
        inside = [_close_up(x, o, fr) for x in others]  # its own close-ups may stay on it
        most = max([0.2, *(_share(f, r) for r, c in zip(rest, inside) if not c)])
        fit = [(sc, orient) for sc in SCALES if 200 <= sc < o.scale for orient in ("portrait", "landscape")
               if (hi - lo + 2 * st.overlap_in * sc <= np.array(frame_in(orient)[2:]) * sc).all()]
        for sc, orient in fit:
            half, pad = np.array(frame_in(orient)[2:]) * sc / 2, st.overlap_in * sc
            best = None
            for u in sorted(np.ndindex(5, 5), key=lambda q: abs(q[0] - 2) + abs(q[1] - 2)):  # from the middle to as far off it as the strip allows
                mid = (lo + hi) / 2 + (np.array(u) / 2 - 1) * (half - pad - (hi - lo) / 2)
                g = (*(mid - half), *(mid + half))
                v = max((_share(g, r) for r in rest), default=0.0)
                if all(c or _share(g, r) <= most for r, c in zip(rest, inside)) and all(_share(g, r) > 0 for r in next_to) and (best is None or v < best[0] - 0.02):
                    best = v, mid
            if best is not None:
                lon, lat = fr.lonlat([best[1]])[0]
                o.scale, o.orient, o.center, o.moved = sc, orient, (float(lon), float(lat)), True
                o.why = "zoomed in on the flood that only this sheet shows"
                break


A_MILE = "most zoomed-in scale that holds a mile of river"


def _moved_pages(sheets: list[Sheet], fr: Frame, river: np.ndarray, along: np.ndarray, st: Settings, flood: np.ndarray = np.zeros((0, 2)), beside: np.ndarray = np.zeros(0)) -> None:
    """The river miles of the pages that were moved, and the reason for a page that holds hardly any river. river, flood: points down the river and in the flood; along, beside: how far below the dam each of
    them is, ft."""
    def held(o: Sheet, p: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = _frame_box(o, fr)
        return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)

    for o in sheets:
        on = np.nonzero(held(o, river))[0]
        if not len(on):  # the end of a side valley that the other pages leave out
            own = held(o, flood) & ~np.any([held(x, flood) for x in sheets if x is not o] or [np.zeros(len(flood), bool)], axis=0)
            if own.any():
                o.rm_from, o.rm_to = (round(max(float(x), 0.0) / 5280.0, 2) for x in (beside[own].min(), beside[own].max()))
                o.why = "the part of the flood beside the river that no other sheet shows" if "project.yaml" not in o.why else o.why
            continue
        if not o.moved:
            continue
        run = max(np.split(on, np.nonzero(np.diff(on) > 1)[0] + 1), key=len)  # not the far side of a bend
        a, b = (max(float(along[k]), 0.0) for k in (run[0], run[-1]))
        o.rm_from, o.rm_to = round(a / 5280.0, 2), round(b / 5280.0, 2)
        if o.why == A_MILE and b - a < 0.9 * st.min_cover_ft:
            o.why = "moved to the part of the flood that only this sheet shows"


def _access_sheets(hom: np.ndarray, rm: np.ndarray, sheets: list[Sheet], fr: Frame, st: Settings) -> list[Sheet]:
    """Sheets for the homes that lose their road but stand outside every sheet of the flood, neighbourhood by
    neighbourhood. A home or two on their own stay on the index and in the table."""
    import shapely

    seen = np.zeros(len(hom), bool)
    for o in sheets:
        x0, y0, x1, y1 = _frame_box(o, fr)
        seen |= (hom[:, 0] > x0) & (hom[:, 0] < x1) & (hom[:, 1] > y0) & (hom[:, 1] < y1)
    left = np.nonzero(~seen)[0]
    if len(left) < MIN_CUT_OFF:
        return []
    lump = shapely.get_parts(shapely.union_all(shapely.buffer(shapely.points(hom[left]), 750.0)))
    groups = [left[shapely.intersects(g, shapely.points(hom[left]))] for g in lump]

    def page(ks: np.ndarray):
        span = np.ptp(hom[ks], axis=0) + 600.0  # with the ground around them
        for sc in [x for x in SCALES if 300 <= x <= min(1000, st.max_detail_scale)]:
            for orient in ("landscape", "portrait"):
                _, _, wi, hi = frame_in(orient)
                if span[0] <= wi * sc and span[1] <= hi * sc and (len(ks) <= st.home_limit or sc == 300):
                    return sc, orient
        return None

    out: list[Sheet] = []
    taken = [_frame_box(o, fr) for o in sheets]
    todo = [g for g in groups if len(g) >= MIN_CUT_OFF]
    while todo:
        ks = todo.pop(0)
        at = page(ks)
        if at is None:  # too wide for one page, or too many homes: split it across its longer side
            ax = int(np.argmax(np.ptp(hom[ks], axis=0)))
            ks = ks[np.argsort(hom[ks, ax])]
            gap = np.diff(hom[ks, ax])
            a, b = len(ks) // 4, max(len(ks) - len(ks) // 4 - 1, len(ks) // 4 + 1)
            cut = a + int(np.argmax(gap[a:b])) + 1
            todo = [g for g in (ks[:cut], ks[cut:]) if len(g) >= MIN_CUT_OFF] + todo
            continue
        # these homes in the middle of the page, moved off center only as far as it takes to clear the other sheets
        lo, hi = hom[ks].min(axis=0) - 300.0, hom[ks].max(axis=0) + 300.0
        c = (lo + hi) / 2
        hw, hh = frame_in(at[1])[2] * at[0] / 2, frame_in(at[1])[3] * at[0] / 2
        spots = [c] + [np.array([x, y]) for x in np.linspace(hi[0] - hw, lo[0] + hw, 7)
                       for y in np.linspace(hi[1] - hh, lo[1] + hh, 7)]

        def cost(q) -> float:
            v = max((_share((q[0] - hw, q[1] - hh, q[0] + hw, q[1] + hh), r) for r in taken), default=0.0)
            return max(v - 0.2, 0.0) + 0.2 * max(abs(q[0] - mid[0]) / hw, abs(q[1] - mid[1]) / hh)

        mid = c
        c = min(spots, key=cost)
        taken.append((c[0] - hw, c[1] - hh, c[0] + hw, c[1] + hh))
        lon, lat = fr.lonlat([c])[0]
        out.append(Sheet(0, "detail", at[0], at[1], (float(lon), float(lat)), round(max(float(rm[ks].min()), 0.0), 2),
                         round(float(rm[ks].max()), 2), 0, f"{len(ks)} properties outside the flood that lose road access and stand on no other sheet",
                         access=True))
    out.sort(key=lambda o: (o.rm_from, o.rm_to))
    for k, o in enumerate(out, len(sheets) + 1):
        o.number = k
    return out


def plan(line: list, floods: list, labels: list[tuple[float, float]], dam: tuple[float, float],
         settings: Optional[Settings] = None, homes: Optional[list[tuple[float, float]]] = None) -> list[Sheet]:
    """Index sheet plus detail sheets down the river. line: the flow path (lon, lat) from the dam down;
    floods: GeoJSON geometries; labels: places that get a label (crossings, facilities, building groups);
    homes: the outlined properties, which get a number."""
    st = settings or Settings()
    fr = Frame(*dam)
    lxy = fr.xy(line)
    sta = _stations(lxy)
    s_dam = float(project_to_line(fr.xy([dam]), lxy, sta)[0][0])
    flood_area = _flood_union(floods, fr)
    fp = np.vstack([_flood_points(floods, fr), _flood_grid(flood_area)])  # its outline and, where it is wide, its middle
    if len(fp):
        fs, _ = project_to_line(fp, lxy, sta)
    else:
        fs = np.zeros(0)
    lab = fr.xy(labels) if labels else np.zeros((0, 2))
    ls = project_to_line(lab, lxy, sta)[0] if len(lab) else np.zeros(0)
    hom = fr.xy(homes) if homes else np.zeros((0, 2))
    hs = project_to_line(hom, lxy, sta)[0] if len(hom) else np.zeros(0)
    s_end = float(max(fs.max() if len(fs) else s_dam, s_dam + 1000.0))
    s_end = min(s_end, float(sta[-1]))

    # what the detail sheets must show, each point with its station down the river: the river from just above
    # the dam to the end of the flood, the flood limits and the dam. A point is pending until a sheet shows it;
    # the next sheet starts at the first pending point.
    rs = np.arange(s_dam - 300.0, s_end, 50.0)
    rs = np.append(rs, s_end)
    keep = fs >= s_dam - 300.0 if len(fp) else np.zeros(0, bool)
    P = np.vstack([np.column_stack([np.interp(rs, sta, lxy[:, 0]), np.interp(rs, sta, lxy[:, 1])]),
                   fp[keep] if len(fp) else np.zeros((0, 2)), fr.xy([dam])])
    S = np.concatenate([rs, fs[keep] if len(fp) else np.zeros(0), [s_dam]])
    pending = np.ones(len(P), bool)  # not yet shown clear of a sheet edge
    shown = np.zeros(len(P), bool)  # on some sheet

    def band(a: float, b: float) -> np.ndarray:
        """The pending points up to station b (none is above a, the first pending point)."""
        k = pending & (S <= b)
        return P[k] if k.any() else P[np.argmin(np.where(pending, S, np.inf))][None, :]

    def fits(pts: np.ndarray, w: float, h: float) -> bool:
        span = pts.max(axis=0) - pts.min(axis=0)
        return span[0] <= w * (1 - 2 * st.margin_frac) and span[1] <= h * (1 - 2 * st.margin_frac)

    def reach(a: float, scale: int, orient: str) -> float:
        """Furthest station b such that the river from a to b fits the frame at this scale."""
        _, _, wi, hi = frame_in(orient)
        w, h = wi * scale, hi * scale
        if not fits(band(a, min(a + 200.0, s_end)), w, h):
            return a
        lo, hi_ = a + 200.0, s_end
        if fits(band(a, s_end), w, h):
            return s_end
        for _ in range(30):
            mid = 0.5 * (lo + hi_)
            if fits(band(a, mid), w, h):
                lo = mid
            else:
                hi_ = mid
            if hi_ - lo < 50.0:
                break
        return lo

    def nlab(a: float, b: float) -> int:
        return int(((ls >= a) & (ls <= b)).sum())

    def nhom(a: float, b: float) -> int:
        return int(((hs >= a) & (hs <= b)).sum())

    def whole(a: float, b: float, scale: int, orient: str) -> bool:
        """True when the page holds the flood's full width from a to b, not only what no sheet shows yet."""
        _, _, wi, hi = frame_in(orient)
        k = (S >= a) & (S <= b)
        return bool(k.any()) and fits(P[k], wi * scale, hi * scale)

    def busy(n: int, m: int) -> bool:
        return n > st.label_limit or m > st.home_limit

    def override(a: float) -> Optional[int]:
        rm = (a - s_dam) / 5280.0
        for o in st.overrides:
            if float(o.get("from_rm", 0)) <= rm + 1e-6 < float(o.get("to_rm", 1e9)):
                return int(o["scale"])
        return None

    def fill(cx: float, cy: float, hw: float, hh: float) -> float:
        """Share of a page that is flood (1 when there is no flood polygon to measure)."""
        from shapely.geometry import box as _box

        if flood_area is None:
            return 1.0
        return flood_area.intersection(_box(cx - hw, cy - hh, cx + hw, cy + hh)).area / (4 * hw * hh)

    def place(a: float, b: float, pts: np.ndarray, sc: int, orient: str) -> tuple[float, float, float, float]:
        """Centre and half-size of the frame for the points pts (the river from a to b). After the first sheet
        the frame slides downstream: its upstream edge overlap_in back over the sheet before, so the spare room
        goes to new river (along each axis the river runs in, not across it). It slides only as far as it
        brings in no more labeled places than it already shows, so a busy sheet stays legible."""
        lo_, hi_p = pts.min(axis=0), pts.max(axis=0)
        cx, cy = (hi_p + lo_) / 2
        _, _, wi, hi = frame_in(orient)
        hw, hh = wi * sc / 2, hi * sc / 2
        if not sheets:
            return cx, cy, hw, hh
        d = np.array([np.interp(b, sta, lxy[:, 0]) - np.interp(a, sta, lxy[:, 0]),
                      np.interp(b, sta, lxy[:, 1]) - np.interp(a, sta, lxy[:, 1])])
        nd = float(np.hypot(*d)) or 1.0
        pad = st.overlap_in * sc
        tx_, ty_ = cx, cy
        if abs(d[0]) > 0.3 * nd:
            tx_ = lo_[0] - pad + hw if d[0] > 0 else hi_p[0] + pad - hw
        if abs(d[1]) > 0.3 * nd:
            ty_ = lo_[1] - pad + hh if d[1] > 0 else hi_p[1] + pad - hh

        def shows(x, y, q=lab):
            return int(((np.abs(q[:, 0] - x) <= hw) & (np.abs(q[:, 1] - y) <= hh)).sum()) if len(q) else 0

        n0, m0 = shows(cx, cy), shows(cx, cy, hom)
        for f in (1.0, 0.75, 0.5, 0.25):
            x, y = cx + f * (tx_ - cx), cy + f * (ty_ - cy)
            if shows(x, y) <= max(n0, st.label_limit) and shows(x, y, hom) <= max(m0, st.home_limit):
                return x, y, hw, hh
        return cx, cy, hw, hh

    sheets: list[Sheet] = []

    def lay_out(banned: list[float]) -> None:
        """Fill `sheets` down the river. banned: the stations of sheets that are not to zoom in for homes."""
        nonlocal pending, shown
        pending, shown = np.ones(len(P), bool), np.zeros(len(P), bool)
        sheets.clear()
        while (~shown).any() and pending.any():
            a = float(S[pending].min())
            calm = any(abs(a - q) < 300.0 for q in banned)
            best = None
            forced = override(max(a, s_dam))
            for orient in ("landscape", "portrait"):
                opts = []
                for sc in SCALES:
                    if forced and sc != forced:
                        continue
                    if not forced and sc > st.max_detail_scale:
                        break
                    b = reach(a, sc, orient)
                    opts.append((sc, b, nlab(a, b), 0 if calm else nhom(a, b)))
                if not opts:
                    continue
                need = min(st.min_cover_ft, s_end - a - 1.0)
                pick, why = None, ""
                for sc, b, n, m in opts:
                    if b - a >= need:
                        if not busy(n, m):
                            pick, why = (sc, b, n, m), (A_MILE
                                                     if need >= st.min_cover_ft - 1.0 else
                                                     "most zoomed-in scale that holds the rest of the flood")
                        else:  # busy: zoom in until the labels fit, holding at least 1,000 ft of river; a finer
                            # sheet may end before the label that would crowd it, and the next sheet takes the rest
                            def cut(o):
                                if o[2] <= st.label_limit:
                                    return o
                                lsa = np.sort(ls[ls >= a])
                                b2 = min(o[1], float(lsa[st.label_limit]) - 50.0)
                                return (o[0], b2, nlab(a, b2), nhom(a, b2))

                            dense = [c for c in map(cut, opts)
                                     if c[0] < sc and c[1] - a >= min(1000.0, need) and not busy(*c[2:])]
                            what = f"{n:,} labeled places" if n > st.label_limit else f"{m:,} numbered properties"
                            if n <= st.label_limit:  # only homes crowd it: zoom in no further than the flood's width allows
                                dense = [c for c in dense if whole(a, c[1], c[0], orient)]
                            near = [c for c in opts if c[0] < sc and c[1] - a >= min(2000.0, need) and whole(a, c[1], c[0], orient)]
                            if dense:
                                pick, why = max(dense, key=lambda o: o[0]), f"zoomed in, a larger area would hold {what}"
                            elif n <= st.label_limit and near:  # homes too close together for the limit: the closest look
                                pick, why = near[0], f"zoomed in as far as the flood's width allows, {what} on it (crowded)"
                            else:
                                pick, why = (sc, b, n, m), f"{what} (crowded)"
                        break
                if pick is None:  # even the largest scale cannot hold a mile: use the one that holds the most
                    pick = max(opts, key=lambda o: (o[1], -o[0]))
                    why = "widest flood: the most river the largest detail scale holds"
                if forced:
                    why = "scale set in project.yaml"
                # a sheet whose labels fit beats a crowded one; then the finer scale; then the longer reach
                cand = (busy(*pick[2:]) and not forced, pick[0], -(pick[1] - a), orient, pick, why)
                if best is None or cand[:3] < best[:3]:
                    best = cand
            _, sc, _, orient, (sc, b, n, m), why = best
            b = max(b, a + 500.0)
            cx, cy, hw, hh = place(a, b, band(a, b), sc, orient)
            # everything on this page is done; the next page starts just past its edge and, sliding back by
            # overlap_in, repeats only that thin strip, for the match line
            inside = (np.abs(P[:, 0] - cx) <= hw) & (np.abs(P[:, 1] - cy) <= hh)
            done = pending & (S <= b)  # this sheet's own stretch
            left = pending & ~(inside | done)
            lspan = (P[left].max(axis=0) - P[left].min(axis=0)) if left.any() else np.zeros(2)
            small = (float(S[left].max() - S[left].min()) < 0.4 * st.min_cover_ft
                     or lspan[0] * lspan[1] < 0.3 * (2 * hw) * (2 * hh)) if left.any() else False
            if left.any() and not forced and small:
                # only a sliver of the flood would be left for one more page: this page takes it, at the same
                # scale if it can, else one scale step out if the flood fills that bigger page at least 60% as well
                # as this one; otherwise the last page zooms in on what is left
                rest = P[pending]
                here = fill(cx, cy, hw, hh)
                for sc2, o2 in sorted(((x, o) for x in (sc, _step_out(sc)) for o in ("portrait", "landscape")
                                       if x <= max(st.max_detail_scale, sc)), key=lambda t: (t[0], t[1] != orient)):
                    _, _, w2, h2 = frame_in(o2)
                    if not (fits(rest, w2 * sc2, h2 * sc2) and nlab(a, s_end) <= max(n, st.label_limit)
                            and (calm or nhom(a, s_end) <= max(m, st.home_limit))):
                        continue
                    c2 = place(a, s_end, rest, sc2, o2)
                    if sc2 == sc or fill(*c2) >= 0.6 * here:
                        sc, orient, b = sc2, o2, s_end
                        cx, cy, hw, hh = c2
                        why = "holds the rest of the flood rather than leave a sliver"
                        inside = (np.abs(P[:, 0] - cx) <= hw) & (np.abs(P[:, 1] - cy) <= hh)
                        done = pending & (S <= b)
                        break
            shown |= inside | done
            pending &= ~(inside | done)
            on = inside[: len(rs)]  # the river on this sheet, for its river-mile range
            rm_to = min(max(b, float(rs[on].max()) if on.any() else b), s_end)
            rm_from = min(a, float(rs[on].min()) if on.any() else a)
            lon, lat = fr.lonlat([[cx, cy]])[0]
            sheets.append(Sheet(len(sheets) + 1, "detail", sc, orient, (float(lon), float(lat)),
                                round(max(rm_from - s_dam, 0) / 5280.0, 2), round((rm_to - s_dam) / 5280.0, 2), n, why))
            sheets[-1].start = a
            if len(sheets) > 200:  # a runaway plan is a bug, not a map set
                raise RuntimeError("map sheet planning did not converge")

    # A finer page beside a river that bends back can end up inside its neighbour. Pull such pages apart; where that
    # does not help, leave out the zoom that caused it.
    banned: list[float] = []
    for _ in range(12):
        lay_out(banned)
        _spread(sheets, fr, P, lab, hom, st)
        f = [_frame_box(o, fr) for o in sheets]
        bad = [o.start for i, o in enumerate(sheets) if "numbered properties" in o.why
               and max((_share(f[i], f[j]) for j in range(len(f)) if j != i), default=0.0) > MAX_OVERLAP]
        if not bad:
            break
        banned += bad
    _absorb(sheets, fr, P, lab, hom, st)
    _tighten(sheets, fr, P, st)
    _moved_pages(sheets, fr, P[: len(rs)], rs - s_dam, st, P, S - s_dam)
    if len(hom):
        sheets += _access_sheets(hom, (hs - s_dam) / 5280.0, sheets, fr, st)

    # index sheet: the whole reach at the most zoomed-in scale that holds it
    corners = [fr.xy(np.asarray(o.corners())) for o in sheets]
    allp = np.vstack([P] + corners)  # the whole flood and every detail sheet's frame
    idx = None
    for orient in ("landscape", "portrait"):
        _, _, wi, hi = frame_in(orient)
        for sc in SCALES:
            if fits(allp, wi * sc, hi * sc):
                if idx is None or sc < idx[0]:
                    idx = (sc, orient)
                break
    sc, orient = idx or (SCALES[-1], "landscape")
    cx, cy = (allp.max(axis=0) + allp.min(axis=0)) / 2
    lon, lat = fr.lonlat([[cx, cy]])[0]
    index = Sheet(0, "index", sc, orient, (float(lon), float(lat)), 0.0, round((s_end - s_dam) / 5280.0, 2),
                  len(ls), "the whole reach")
    return [index] + sheets


# ------------------------------------------------------------------ drawing

def _patch(geom, fr: Frame, **kw):
    """A matplotlib patch for a shapely (Multi)Polygon in lon/lat, holes included."""
    verts, codes = [], []
    for part in getattr(geom, "geoms", [geom]):
        for ring in [part.exterior, *part.interiors]:
            xy = fr.xy(np.asarray(ring.coords))
            verts += list(xy)
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return PathPatch(MPath(verts, codes), **kw)


def _nice_bar(scale: int) -> int:
    """A round scale bar length near 2 inches."""
    target = 2.0 * scale
    # feet up to a mile, then whole miles (1, 2, 5, 10, 20, 50), so the label is a round figure
    for v in (50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 5280, 10560, 26400, 52800, 105600, 264000):
        if v >= target * 0.6:
            return v
    return int(target)


@dataclass
class Layers:
    """Everything a sheet draws, in lon/lat."""
    line: list
    floods: dict[str, Any]  # limit id -> GeoJSON geometry (or FeatureCollection): every limit available
    flood_labels: dict[str, str]  # limit id -> legend text (from config/map_scenarios.yaml)
    locations: list[dict]  # name, kind, lat, lon, river_mile, count, results {limit id: depth/arrival/peak}
    buildings: list[dict] = field(default_factory=list)  # lon, lat, occ, impacted
    parcels: Optional[dict] = None  # GeoJSON FeatureCollection
    screening: bool = False  # True: the flood is the screening corridor, not HEC-RAS results
    confirmed: bool = True  # False: no official study has confirmed OpenEAP's own model
    level: str = ""  # of OpenEAP's own model, as hec/level.py names it
    synthetic: bool = False
    printed: list[str] = field(default_factory=list)  # limits drawn on the sheets, largest first
    limit_style: dict[str, dict] = field(default_factory=dict)  # limit id -> color, style
    rule_line: str = ""  # which regulation sets the limits
    notes: list[str] = field(default_factory=list)  # map notes (clean-up of the limits, merged limits)
    impacts: Optional[Impacts] = None  # impacted and cut-off properties, outlined and numbered
    dams: list[dict] = field(default_factory=list)  # other sizeable dams: name, lon, lat, fails, status
    cascade_line: str = ""  # which cascade failures the flood includes
    sections: list[dict] = field(default_factory=list)  # results at river miles (eap/sections.py)
    section_names: dict[str, str] = field(default_factory=dict)  # breach limit id -> its short name in the section labels
    limit_changes: dict[str, list[dict]] = field(default_factory=dict)  # limit id -> what the clean-up added and left out (eap/limits.py)
    model_end: float = 0.0  # the river mile where the HEC-RAS model ends while the river goes on; 0: not known
    end_line: list = field(default_factory=list)  # the last cross section of OpenEAP's own model, or the lower edge of its 2D area (lon/lat): the limits stop along it
    end_river: str = ""  # the large river it ends at, with room for the flood
    end_road: str = ""  # the closed road that holds the whole flood back there, inside the model
    goes_on: list[dict] = field(default_factory=list)  # where a printed limit is no shore, because the model ends beside the river too (open_ends)


LINESTYLE = {"solid": "-", "dashed": (0, (7, 3.5)), "dotted": (0, (1.2, 2.2)), "dashdot": (0, (7, 2.5, 1.5, 2.5))}
STYLE = {
    "flood": dict(fc="#1e88e5", ec="#0d47a1", alpha=0.42, lw=1.2),
    "flood_screening": dict(fc="#ffb300", ec="#e65100", alpha=0.28, lw=1.4, ls="--"),
    "line": dict(color="#4fc3f7", lw=1.0),
    "parcel": dict(fc="none", ec="#e0e0e0", lw=0.4, alpha=0.8),
}
ROAD_STYLE = {"closed": dict(color="#ff6d00", lw=2.0), "cut": dict(color=STATUS_COLOR["access"], lw=1.8, ls=(0, (4, 2)))}
OPEN_END = dict(color="#212121", lw=2.0, ls=(0, (6, 3)))  # the model ends there, the flood goes on
LAST_NEAR_FT, LAST_BESIDE_FT = 1000.0, 40.0  # the model's last line is this near to where the limits leave the river, and a limit that stops along it so near to it
DAM_COLOR = {True: "#ff9100", False: "#e0e0e0"}  # another dam that fails too, or not
MARK = {"road crossing": ("s", "#fdd835"), "railroad crossing": ("P", "#fdd835"), "buildings": ("o", "#ff7043")}


def _geoms(obj) -> list:
    from shapely.geometry import shape

    if obj is None:
        return []
    if obj.get("type") == "FeatureCollection":
        return [shape(f["geometry"]) for f in obj["features"] if f.get("geometry")]
    if obj.get("type") == "Feature":
        return [shape(obj["geometry"])]
    return [shape(obj)]


REACHED_FT = 0.1  # a place is inside a limit when the maximum depth there is over this (the limit's definition)


def map_kind(kind: Optional[str]) -> str:
    """The map symbol for a location type, however it was written: rail and road crossings (bridges and
    culverts count as road crossings), building clusters, else a critical place."""
    k = (kind or "").lower()
    if "rail" in k:
        return "railroad crossing"
    if any(w in k for w in ("road", "bridge", "culvert", "crossing", "highway", "street")):
        return "road crossing"
    if k == "buildings":
        return "buildings"
    return "facility"


def hmm(hr: Optional[float]) -> str:
    """Hours as h:mm, rounded to 5 minutes (FEMA P-946 Table 11-4 style rounding for map annotation)."""
    if hr is None:
        return "-"
    m = int(round(float(hr) * 60.0 / 5.0) * 5)
    return f"{'-' if m < 0 else ''}{abs(m) // 60}:{abs(m) % 60:02d}"  # before the breach, as where a side stream brings the storm's flood sooner: 6 hours 50 minutes before it read "-7:10"


def _limit_lines(g, fr: Frame) -> list[np.ndarray]:
    """The outline of a limit polygon as local-plane polylines."""
    b = g.boundary
    parts = list(getattr(b, "geoms", [b]))
    return [fr.xy(np.asarray(x.coords)) for x in parts if not x.is_empty]


def draw_sheet(sheet: Sheet, sheets: list[Sheet], layers: Layers, scenario: str, meta: dict,
               imagery: Optional[Callable] = None) -> plt.Figure:
    """One map sheet. meta: dam, nid, scenario label, prepared, credits; imagery(bbox, w, h) -> (img, credit)."""
    from shapely.geometry import box

    pw, ph = PAGE[sheet.orient]
    fig = plt.figure(figsize=(pw, ph))
    l, b, w, h = frame_in(sheet.orient)
    ax = fig.add_axes([l / pw, b / ph, w / pw, h / ph])
    fr = Frame(*sheet.center)
    gw, gh = sheet.ground_ft
    ax.set_xlim(-gw / 2, gw / 2)
    ax.set_ylim(-gh / 2, gh / 2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    bb = sheet.bbox()
    clip = box(*bb)
    credit = ""
    if imagery is not None:
        img, credit = imagery(*sheet.imagery_request())
        if img is not None:
            ax.imshow(img, extent=(-gw / 2, gw / 2, -gh / 2, gh / 2), origin="upper", zorder=0, interpolation="bilinear")
    if not credit:
        ax.set_facecolor("#e8eef2")
        ax.text(0.5, 0.02, "aerial imagery unavailable for this sheet", transform=ax.transAxes, ha="center",
                fontsize=8, color="#555", zorder=9)
    if layers.parcels:
        for g in _geoms(layers.parcels):
            if g.intersects(clip):
                ax.add_patch(_patch(g, fr, zorder=1, **STYLE["parcel"]))
    if layers.screening or not layers.printed:
        style = STYLE["flood_screening"] if layers.screening else STYLE["flood"]
        for g in _geoms(layers.floods.get(scenario)):
            g = g.intersection(clip.buffer(0.01))
            if not g.is_empty:
                ax.add_patch(_patch(g, fr, zorder=2, **style))
    else:  # each required limit as its own line (largest first, a faint tint inside it), as EAP maps show them
        halo = [pe.Stroke(linewidth=3.6, foreground="black", alpha=0.55), pe.Normal()]
        for i, sid in enumerate(layers.printed):
            st = layers.limit_style.get(sid, {})
            for g in _geoms(layers.floods.get(sid)):
                g = g.intersection(clip.buffer(0.01))
                if g.is_empty:
                    continue
                if i == 0:
                    ax.add_patch(_patch(g, fr, zorder=2, fc=st.get("color", "#e53935"), ec="none", alpha=0.10))
                for xy in _limit_lines(g, fr):
                    ax.plot(xy[:, 0], xy[:, 1], color=st.get("color", "#e53935"), lw=2.0 - 0.2 * i,
                            ls=LINESTYLE.get(st.get("style", "solid"), "-"), zorder=3 + 0.1 * i, path_effects=halo,
                            solid_capstyle="round")
    lxy = fr.xy(layers.line)
    ax.plot(lxy[:, 0], lxy[:, 1], zorder=3, **STYLE["line"])
    # river miles along the flow path
    sta = _stations(lxy)
    s0 = float(project_to_line(fr.xy([meta["dam_lonlat"]]), lxy, sta)[0][0])
    step = 1.0 if sheet.scale >= 400 else 0.5
    if sheet.kind == "index":
        step = 1.0 if sheet.scale < 3000 else 2.0
    for rm in np.arange(step, (sta[-1] - s0) / 5280.0, step):
        s = s0 + rm * 5280.0
        x, y = np.interp(s, sta, lxy[:, 0]), np.interp(s, sta, lxy[:, 1])
        if abs(x) < gw / 2 - 0.55 * sheet.scale and abs(y) < gh / 2 - 0.25 * sheet.scale:
            ax.plot(x, y, "o", ms=3, color="white", mec="#0d47a1", zorder=4)
            ax.annotate(f"RM {rm:g}", (x, y), xytext=(4, -9), textcoords="offset points", fontsize=7, color="white",
                        weight="bold", zorder=4, path_effects=[pe.withStroke(linewidth=2, foreground="#0d47a1")])
    shown: set[str] = set()  # point symbols on this sheet; the legend lists only these
    tags = _draw_impacts(ax, sheet, layers, fr, clip, shown) if layers.impacts is not None else []
    # buildings
    judged = layers.impacts is not None and bool(layers.impacts.structures)  # their footprints are drawn instead
    blds = [q for q in layers.buildings if layers.screening or q.get("impacted")]
    if blds and sheet.kind == "detail" and not judged:
        bx = fr.xy([(q["lon"], q["lat"]) for q in blds])
        k = (np.abs(bx[:, 0]) < gw / 2) & (np.abs(bx[:, 1]) < gh / 2)
        if k.any():
            shown.add("buildings")
        ax.plot(bx[k, 0], bx[k, 1], "s", ms=3.2 if sheet.scale <= 500 else 2.2,
                color="#ff7043" if layers.screening else "#d50000", mec="#bf360c" if layers.screening else "white",
                mew=0.4, zorder=5, ls="none")
    u = sheet.scale  # ground feet per inch of paper
    bar = _nice_bar(sheet.scale)
    # the match lines to the neighbouring sheets (a detail sheet), worked out first so the scale bar can keep
    # off them: it goes in the lower-left corner, else the lower-right, else the upper-left
    matches = []
    if sheet.kind == "detail":
        for o in sheets:
            if o.kind == "detail" and abs(o.number - sheet.number) == 1 and not (o.access or sheet.access):
                g = _match_geom(sheet, o, fr, lxy, sta, s0)
                if g is not None:
                    matches.append((o, *g))
    bw, bh = bar + 1.6 * u, 0.9 * u
    corners = [(-gw / 2, -gh / 2), (gw / 2 - bw, -gh / 2), (-gw / 2, gh / 2 - bh)]
    bar_at = next((c for c in corners if not any(box(c[0], c[1], c[0] + bw, c[1] + bh).intersects(m[1])
                                                 for m in matches)), corners[0])
    # the north arrow goes in the corner with the fewest outlined properties under it, the upper right if they tie
    aw, ah = max(0.75 * u, 0.065 * gw), max(1.1 * u, 0.125 * gh)
    arrows = [(gw / 2 - aw, gh / 2 - ah), (-gw / 2, gh / 2 - ah), (gw / 2 - aw, -gh / 2), (-gw / 2, -gh / 2)]
    taken = [box(bar_at[0], bar_at[1], bar_at[0] + bw, bar_at[1] + bh)] + [m[1].buffer(0.1 * u) for m in matches]
    homes = [_bounds_box(q, fr) for q in (layers.impacts.properties if layers.impacts is not None else [])]

    def under(c) -> tuple:
        b_ = box(c[0], c[1], c[0] + aw, c[1] + ah)
        return any(b_.intersects(t) for t in taken), sum(b_.intersects(h_) for h_ in homes)

    north = min(arrows, key=under)
    keep_out = [(bar_at[0], bar_at[1], bar_at[0] + bw, bar_at[1] + bh), (*north, north[0] + aw, north[1] + ah)]
    placed: list[tuple] = list(keep_out)
    dx_, dy_ = fr.xy([meta["dam_lonlat"]])[0]
    here = abs(dx_) < gw / 2 and abs(dy_) < gh / 2
    if here:  # the dam's mark and its name, which goes to the left where it would run off the sheet on the right: labels keep clear of both
        name_w = (0.075 * len(meta["dam"]) + 0.1) * u
        left = dx_ + 0.125 * u + name_w > gw / 2 and gw / 2 + dx_ > gw / 2 - dx_
        placed += [(dx_ - 0.1 * u, dy_ - 0.1 * u, dx_ + 0.1 * u, dy_ + 0.12 * u),
                   (dx_ - 0.125 * u - name_w, dy_ + 0.05 * u, dx_ - 0.1 * u, dy_ + 0.28 * u) if left else (dx_ + 0.1 * u, dy_ + 0.05 * u, dx_ + 0.125 * u + name_w, dy_ + 0.28 * u)]
    match_lines: list = []  # labels keep off the match lines too, not only their tags
    # the index shows every detail sheet's frame and number; a detail sheet shows the match lines to its neighbours
    if sheet.kind == "index":
        for o in sheets:
            if o.kind != "detail":
                continue
            pts = fr.xy(o.corners())
            ax.plot(pts[:, 0], pts[:, 1], color="white", lw=1.4, zorder=9)
            # the number in the frame's upper-left corner, away from the river through its middle
            ax.text(pts[:4, 0].min() + 0.06 * u, pts[:4, 1].max() - 0.06 * u, f"{o.number}", ha="left", va="top",
                    fontsize=11, weight="bold", color="white", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="#212121", ec="none", alpha=0.8))
    else:
        for o, seg, river_at in matches:
            _match_line(ax, sheet, (f"MATCH LINE: SEE SHEET {o.number}", f"SEE SHEET {o.number}"), seg, river_at, placed)
            match_lines.append(seg)
        end = _model_end(sheet, layers, fr, lxy, sta, s0)
        if end is not None:
            rm = f"{layers.model_end:.1f}"
            goes = f"HEC-RAS MODEL ENDS AT {layers.end_river.upper()}, RIVER MILE {rm}" if layers.end_river else f"HEC-RAS MODEL ENDS HERE, RIVER MILE {rm}: THE FLOOD GOES ON"
            says = (goes, f"MODEL ENDS, RIVER MILE {rm}", "MODEL ENDS")
            if layers.end_road:
                says = (f"{layers.end_road.upper()} HOLDS THE FLOOD BACK: BLOCKED IN THIS MODEL", "A ROAD HOLDS THE FLOOD BACK: BLOCKED IN THIS MODEL", "HELD BACK BY A BLOCKED ROAD")
            _match_line(ax, sheet, says, *end, placed, OPEN_END["color"])
            match_lines.append(end[0])
        if _open_ends(ax, sheet, layers, fr, placed):
            shown.add("goes_on")
    if sheet.kind == "detail" and not sheet.access and layers.sections and layers.printed:
        from shapely.ops import unary_union

        from . import sections as XS

        wide = unary_union([g for sid in layers.printed if sid in layers.section_names for g in _geoms(layers.floods.get(sid))])
        pts = fr.xy([(q["longitude"], q["latitude"]) for q in layers.locations if map_kind(q.get("kind")) != "buildings"]
                    or [(1e3, 1e3)])
        if not wide.is_empty and XS.draw(ax, sheet, fr, layers.sections, layers.section_names, lxy, sta, s0, wide, placed, pts, [h.bounds for h in homes], match_lines):
            shown.add("section")
    # labeled places, placed greedily so labels do not overlap
    listed: list[str] = []
    char_w, line_h = 0.075, 0.13  # inches at 7 pt, approximate
    for loc in sorted(layers.locations, key=lambda q: q.get("river_mile") or 0):
        x, y = fr.xy([(loc["longitude"], loc["latitude"])])[0]
        if abs(x) > gw / 2 or abs(y) > gh / 2:
            continue
        kind = map_kind(loc.get("kind"))
        if sheet.kind == "index" and kind == "buildings":
            continue
        m, c = MARK.get(kind, ("*", "#ec407a"))  # "facility" is the star
        if kind == "buildings" and layers.buildings:
            m = None
        if m:
            ax.plot(x, y, m, ms=8 if m == "*" else 6, color=c, mec="black", mew=0.6, zorder=6)
            shown.add(kind)
        if sheet.kind == "index":  # the index shows where things are; the detail sheets name them
            continue
        n_ = loc.get("count")
        txt = loc["name"] if kind != "buildings" else f"{n_ or ''} {'building' if n_ == 1 else 'buildings'}, RM {loc.get('river_mile', 0):g}".strip()
        for sid in layers.printed:  # breach-wave arrival (h:mm from the start of the breach) and depth
            r = (loc.get("results") or {}).get(sid)
            if r and sid != "sdf_no_breach":
                lab = layers.limit_style.get(sid, {}).get("short", sid)
                dep = r.get("max_depth_ft")
                if dep is not None and dep <= REACHED_FT:
                    txt += f"\n{lab} not reached"
                else:
                    when = "" if r.get("arrival_hr") is None and dep is not None else hmm(r.get("arrival_hr")) + ("" if dep is None else ", ")  # no time where the failure adds less than 1 ft
                    txt += f"\n{lab} {when}" + (f"{dep:.1f} ft" + (f" over the {r['over']}" if r.get("over") in ("ground", "streambed") else "") if dep is not None else "")
        lines = txt.split("\n")
        tw, th = max(len(t) for t in lines) * char_w * sheet.scale, len(lines) * line_h * sheet.scale
        spot = None
        pad = 0.12 * sheet.scale
        # first a spot clear of other labels and of the match lines; failing that, one that only crosses a line
        for avoid_lines in (True, False):
            for dx, dy, ha, va in ((1, 1, "left", "bottom"), (1, -1, "left", "top"), (-1, 1, "right", "bottom"),
                                   (-1, -1, "right", "top")):
                x0 = x + dx * 0.08 * sheet.scale + (0 if dx > 0 else -tw)
                y0 = y + dy * 0.06 * sheet.scale + (0 if dy > 0 else -th)
                rect = (x0, y0, x0 + tw, y0 + th)
                inside = rect[0] > -gw / 2 and rect[2] < gw / 2 and rect[1] > -gh / 2 and rect[3] < gh / 2
                clear = not any(not (rect[2] < p[0] or rect[0] > p[2] or rect[3] < p[1] or rect[1] > p[3])
                                for p in placed)
                if avoid_lines and clear:
                    grown = box(rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad)
                    clear = not any(grown.intersects(ln) for ln in match_lines)
                if inside and clear:
                    spot = (dx, dy, ha, va, rect)
                    break
            if spot:
                break
        if spot is None and any(_shows(o, fr, x, y) for o in sheets
                                if o.kind == "detail" and abs(o.number - sheet.number) == 1 and not o.access):
            continue  # on the edge strip and labeled on the neighbouring sheet: the marker is enough here
        if spot is None:  # no room: number it and list it in the title block
            listed.append(txt.replace("\n", ", "))
            ax.annotate(str(len(listed)), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, weight="bold",
                        color="black", bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="black", lw=0.5), zorder=7)
            continue
        dx, dy, ha, va, rect = spot
        placed.append(rect)
        ax.annotate(txt, (x, y), xytext=(dx * 0.08 * 72, dy * 0.06 * 72), textcoords="offset points", fontsize=7,
                    ha=ha, va=va, zorder=7, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    for o in layers.dams:  # the other dams on the river, labeled before the property numbers so that those keep clear
        ox, oy = fr.xy([(o["lon"], o["lat"])])[0]
        if abs(ox) >= gw / 2 or abs(oy) >= gh / 2:
            continue
        c = DAM_COLOR[bool(o["fails"])]
        ax.plot(ox, oy, "^", ms=11, color=c, mec="black", mew=1.0, zorder=8)
        shown.add("dam:fails" if o["fails"] else "dam:holds")
        lines = [o["name"], f"({o['status']})"]
        w, h = (max(map(len, lines)) * 0.085 + 0.1) * sheet.scale, 0.32 * sheet.scale
        gap = 0.12 * sheet.scale
        spots = [(dx, dy, (ox + gap if dx > 0 else ox - gap - w, oy + gap if dy > 0 else oy - gap - h))
                 for dx, dy in ((1, -1), (-1, -1), (1, 1), (-1, 1))]
        rects = [(dx, dy, (x0, y0, x0 + w, y0 + h)) for dx, dy, (x0, y0) in spots]
        fits = [q for q in rects if q[2][0] > -gw / 2 and q[2][2] < gw / 2 and q[2][1] > -gh / 2 and q[2][3] < gh / 2]
        free = [q for q in fits if not any(not (q[2][2] < p[0] or q[2][0] > p[2] or q[2][3] < p[1] or q[2][1] > p[3])
                                           for p in placed)]
        dx, dy, rect = (free or fits or rects)[0]
        placed.append(rect)
        ax.annotate("\n".join(lines), (ox, oy), xytext=(dx * 0.12 * 72, dy * 0.12 * 72), textcoords="offset points",
                    fontsize=7.5, weight="bold", ha="left" if dx > 0 else "right", va="bottom" if dy > 0 else "top",
                    color="black", zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc=c, ec="black", lw=0.6))
    if tags:
        status = {r["no"]: r["status"] for r in layers.impacts.properties}
        tags.sort(key=lambda t: status.get(t[0]) != "impacted")  # the impacted ones choose their place first
        tags, grouped = _label_neighborhoods(ax, tags, status, sheet, placed)
        if grouped:
            shown.add("neighborhoods")
    untagged = _tag_properties(ax, tags, sheet, placed)
    # the dam
    if here:
        ax.plot(dx_, dy_, "^", ms=13, color="#d50000", mec="white", mew=1.2, zorder=8)
        shown.add("dam")
        ax.annotate(meta["dam"], (dx_, dy_), xytext=(-9 if left else 9, 6), textcoords="offset points", fontsize=9, weight="bold", ha="right" if left else "left",
                    color="white", zorder=8, bbox=dict(boxstyle="round,pad=0.25", fc="#d50000", ec="none"))
    # north arrow and scale bar, inside the frame
    ax_, ay_ = 0.965 if north[0] > 0 else 0.035, 0.895 if north[1] > 0 else 0.03
    ax.annotate("N", xy=(ax_, ay_ + 0.07), xytext=(ax_, ay_), xycoords="axes fraction", ha="center", va="center",
                fontsize=13, weight="bold", color="black", zorder=10,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    x0, y0 = bar_at[0] + 0.35 * sheet.scale, bar_at[1] + 0.35 * sheet.scale
    ax.add_patch(Rectangle((x0 - 0.15 * sheet.scale, y0 - 0.15 * sheet.scale), bar + 0.3 * sheet.scale + 0.9 * sheet.scale,
                           0.62 * sheet.scale, fc="white", ec="none", alpha=0.85, zorder=10))
    for i in range(4):
        ax.add_patch(Rectangle((x0 + i * bar / 4, y0), bar / 4, 0.08 * sheet.scale, fc="black" if i % 2 == 0 else "white",
                               ec="black", lw=0.6, zorder=11))
    unit = (f"{bar:,} ft" if bar < 5280 else f"{bar / 5280:g} mi")
    ax.text(x0 + bar + 0.1 * sheet.scale, y0, unit, fontsize=8, va="bottom", zorder=11)
    ax.text(x0, y0 + 0.17 * sheet.scale, f"1 in = {sheet.scale:,} ft (11 x 17 print)", fontsize=8, zorder=11)
    if layers.synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC DEMO DATA\nNOT AN ENGINEERING RESULT", transform=ax.transAxes, ha="center",
                va="center", fontsize=34, color="red", alpha=0.3, rotation=25, weight="bold", zorder=12)
    for sp in ax.spines.values():
        sp.set_linewidth(1.5)
    _title_block(fig, sheet, sheets, layers, scenario, meta, credit, listed, shown, untagged)
    return fig


def _draw_impacts(ax, sheet: Sheet, layers: Layers, fr: Frame, clip, shown: set) -> list[tuple]:
    """The impacted and cut-off properties: an outline around each one's buildings (a hollow square where the outline
    would be too small to see), the affected buildings solid, and the roads the flood closes or cuts off. Returns
    the property numbers to letter: (number, bounds and shape of the piece of outline it goes beside, in the local plane). A
    property in separate pieces gets its number at the largest, and again at any other half an inch or more away."""
    import shapely
    from shapely.geometry import box, shape

    imp, tags = layers.impacts, []
    if sheet.kind == "index":  # one small dot a property: the outlines are on the detail sheets
        gw, gh = sheet.ground_ft
        for st in ("access", "impacted"):
            rows = [r for r in imp.properties if r["status"] == st]
            if not rows:
                continue
            xy = fr.xy([(r["longitude"], r["latitude"]) for r in rows])
            k = (np.abs(xy[:, 0]) < gw / 2) & (np.abs(xy[:, 1]) < gh / 2)
            if k.any():
                shown.add(f"property:{st}")
                ax.plot(xy[k, 0], xy[k, 1], "o", ms=3.2, color=STATUS_COLOR[st], mec="black", mew=0.35, zorder=5, ls="none")
        return tags
    halo = [pe.Stroke(linewidth=3.4, foreground="black", alpha=0.5), pe.Normal()]
    for kind, roads in (("closed", imp.roads_closed), ("cut", imp.roads_cut)):
        # the worst case of the limits: a road any of them closes is drawn closed, not cut off
        g = [shape(x) for x in roads.values()]
        g = shapely.union_all(g).intersection(clip) if g else None
        if kind == "cut" and g is not None and imp.roads_closed:
            wet = shapely.union_all([shape(x) for x in imp.roads_closed.values()])
            g = g.difference(wet.buffer(1e-6))
        for part in shapely.get_parts(g) if g is not None and not g.is_empty else []:
            if part.geom_type == "LineString":
                xy = fr.xy(np.asarray(part.coords))
                ax.plot(xy[:, 0], xy[:, 1], zorder=4.2, path_effects=halo, solid_capstyle="butt", **ROAD_STYLE[kind])
                if np.hypot(*np.diff(xy, axis=0).T).sum() > 0.1 * sheet.scale:  # long enough to see
                    shown.add(f"road:{kind}")
    for b in imp.structures:
        g = shape(b["geometry"])
        if g.intersects(clip):
            ax.add_patch(_patch(g, fr, zorder=4.6, fc="#d50000" if b["status"] == "impacted" else "#1b5e20", ec="white",
                                lw=0.3))
            shown.add(f"structure:{b['status']}")
    for r in imp.properties:
        g = shape(r["geometry"])
        if not g.intersects(clip):
            continue
        c = STATUS_COLOR[r["status"]]
        ax.add_patch(_patch(g, fr, zorder=4.4, fc=c, ec="none", alpha=0.25))
        ax.add_patch(_patch(g, fr, zorder=4.8, fc="none", ec=c, lw=1.5, path_effects=halo))
        shown.add(f"property:{r['status']}")
        boxes: list[tuple] = []
        pieces = shapely.get_parts(g)
        for piece in pieces[np.argsort(-shapely.area(pieces))]:
            seen = piece.intersection(clip)  # a property across the page edge: the part on this sheet
            seen = max((q for q in shapely.get_parts(seen) if q.geom_type == "Polygon" and not q.is_empty),
                       key=lambda q: q.area, default=None)
            if seen is None:
                continue
            xy = fr.xy(np.asarray(seen.exterior.coords))
            x0, y0, x1, y1 = xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()
            if seen.area < 0.5 * piece.area and min(x1 - x0, y1 - y0) < 0.03 * sheet.scale:
                continue  # a sliver along the page edge: the next sheet shows the property
            small = max(x1 - x0, y1 - y0) < 0.11 * sheet.scale
            if small:  # under about a tenth of an inch on paper
                ax.plot((x0 + x1) / 2, (y0 + y1) / 2, "s", ms=8, mfc="none", mec=c, mew=1.4, zorder=4.8)
                h = 0.056 * sheet.scale
                x0, x1, y0, y1 = (x0 + x1) / 2 - h, (x0 + x1) / 2 + h, (y0 + y1) / 2 - h, (y0 + y1) / 2 + h
            apart = [np.hypot(max(x0 - b[2], b[0] - x1, 0.0), max(y0 - b[3], b[1] - y1, 0.0)) for b in boxes]
            if not boxes or min(apart) >= 0.5 * sheet.scale:
                boxes.append((x0, y0, x1, y1))
                tags.append((r["no"], boxes[-1], box(*boxes[-1]) if small else shapely.Polygon(xy)))
    return tags


def _bounds_box(row: dict, fr: Frame):
    """The bounds of an outlined property in the sheet's plane."""
    from shapely.geometry import box, shape

    x0, y0, x1, y1 = shape(row["geometry"]).bounds
    (ax, ay), (bx, by) = fr.xy([(x0, y0), (x1, y1)])
    return box(ax, ay, bx, by)


GROUP_MIN = 15  # dry, cut-off properties this many together, and closer than GROUP_IN on paper, get one label instead of a number each
GROUP_IN = 0.4


def _label_neighborhoods(ax, tags: list[tuple], status: dict, sheet: Sheet, placed: list) -> tuple[list[tuple], int]:
    """One label for each crowded neighborhood that stays dry but loses its road access: its numbers would cover the map. Returns the tags
    that still get a number, and how many properties the labels stand for."""
    import shapely
    from shapely.geometry import box

    u = sheet.scale
    gw, gh = sheet.ground_ft
    dry = [t for t in tags if status.get(t[0]) == "access"]
    if len(dry) < GROUP_MIN:
        return tags, 0
    outlines = shapely.STRtree([box(*t[1]) for t in tags])
    near = shapely.union_all([box(*t[1]).buffer(0.15 * u, join_style="mitre") for t in dry])
    grouped: set = set()
    for part in shapely.get_parts(near):
        nos = {t[0] for t in dry if part.contains(box(*t[1]).centroid)}
        if len(nos) < GROUP_MIN or part.area / len(nos) > (GROUP_IN * u) ** 2:
            continue
        words = f"{len(nos)} properties: dry, road access cut off"
        w, h = (len(words) * 0.069 + 0.1) * u, 0.17 * u
        x0, y0, x1, y1 = part.bounds
        c, best = part.representative_point(), None
        for x in np.arange(max(x0 - w, -gw / 2 + 0.05 * u), min(x1, gw / 2 - 0.05 * u - w) + 1, 0.15 * u):
            for y in np.arange(max(y0 - h, -gh / 2 + 0.05 * u), min(y1, gh / 2 - 0.05 * u - h) + 1, 0.1 * u):
                r = (x, y, x + w, y + h)
                if any(not (r[2] < p[0] or r[0] > p[2] or r[3] < p[1] or r[1] > p[3]) for p in placed) or not part.intersects(box(*r)):
                    continue
                cost = len(outlines.query(box(*r), predicate="intersects")) + 0.5 * np.hypot(x + w / 2 - c.x, y + h / 2 - c.y) / u
                if best is None or cost < best[0]:
                    best = (cost, r)
        if best is None:
            continue
        r = best[1]
        placed.append(r)
        grouped |= nos
        ax.text((r[0] + r[2]) / 2, (r[1] + r[3]) / 2, words, fontsize=7, weight="bold", ha="center", va="center", color="black", zorder=7,
                bbox=dict(boxstyle="round,pad=0.2", fc=STATUS_COLOR["access"], ec="black", lw=0.5, alpha=0.9))
    return [t for t in tags if t[0] not in grouped], len(grouped)


def _tag_properties(ax, tags: list[tuple], sheet: Sheet, placed: list) -> int:
    """Each property's number beside its outline, where there is room; returns how many had none."""
    from shapely.geometry import box

    gw, gh = sheet.ground_ft
    u, lettered = sheet.scale, set()
    for no, (x0, y0, x1, y1), outline in tags:
        w, h, gap = (0.052 * len(str(no)) + 0.02) * u, 0.085 * u, 0.015 * u
        spots = [(x1 + gap, (y0 + y1 - h) / 2), (x0 - gap - w, (y0 + y1 - h) / 2), ((x0 + x1 - w) / 2, y1 + gap),
                 ((x0 + x1 - w) / 2, y0 - gap - h), (x1 + gap, y1 + gap), (x0 - gap - w, y1 + gap),
                 (x1 + gap, y0 - gap - h), (x0 - gap - w, y0 - gap - h)]
        # an L or a long diagonal lot fills little of its bounds: beside its outermost corners instead
        c = np.asarray(outline.exterior.coords)
        if outline.area < 0.75 * (x1 - x0) * (y1 - y0):
            (rx, ry), (lx, ly), (ux, uy), (dx, dy) = (c[c[:, 0].argmax()], c[c[:, 0].argmin()], c[c[:, 1].argmax()],
                                                      c[c[:, 1].argmin()])
            spots = [(rx + gap, ry - h / 2), (lx - gap - w, ly - h / 2), (ux - w / 2, uy + gap),
                     (dx - w / 2, dy - gap - h)] + spots
        for x, y in spots:
            r = (x, y, x + w, y + h)
            if box(*r).distance(outline) > 0.06 * u:  # it would read as nobody's number
                continue
            if r[0] < -gw / 2 or r[2] > gw / 2 or r[1] < -gh / 2 or r[3] > gh / 2:
                continue
            if any(not (r[2] < p[0] or r[0] > p[2] or r[3] < p[1] or r[1] > p[3]) for p in placed):
                continue
            placed.append(r)
            lettered.add(no)
            ax.text(x + w / 2, y + h / 2, str(no), fontsize=6, weight="bold", color="white", ha="center",
                    va="center_baseline", zorder=6.5, path_effects=[pe.withStroke(linewidth=1.8, foreground="black")])
            break
    return len({t[0] for t in tags} - lettered)


def _shows(other: Sheet, fr: Frame, x: float, y: float) -> bool:
    """True when another sheet shows the point (local x, y) well inside its frame, with room for a label."""
    ocx, ocy = fr.xy([other.center])[0]
    ow, oh = other.ground_ft
    inset = 1.0 * other.scale
    return abs(x - ocx) <= ow / 2 - inset and abs(y - ocy) <= oh / 2 - inset


def _match_geom(sheet: Sheet, other: Sheet, fr: Frame, lxy: np.ndarray, sta: np.ndarray, s0: float):
    """The match line between two consecutive sheets: where one sheet hands over to the next. It runs across
    the strip where they overlap, between the two points where their edges cross, so it divides what only the
    first sheet shows from what only the second does. Both sheets draw the same line. Returns (the line,
    where the river crosses it) in the sheet's plane, or None."""
    from shapely.geometry import LineString, box

    first, second = (sheet, other) if sheet.number < other.number else (other, sheet)
    gw, gh = sheet.ground_ft
    ow, oh = other.ground_ft
    ocx, ocy = fr.xy([other.center])[0]
    mine = box(-gw / 2, -gh / 2, gw / 2, gh / 2)
    theirs = box(ocx - ow / 2, ocy - oh / 2, ocx + ow / 2, ocy + oh / 2)
    both = mine.intersection(theirs)
    if both.is_empty or both.area <= 0:
        return None
    small, big = sorted((sheet, other), key=lambda o: o.scale)
    if _close_up(small, big, fr):  # across the close-up where the river leaves it, or comes in: a quarter inch in from its edge
        b, at = (mine if small is sheet else theirs).bounds, s0 + 5280.0 * (first.rm_to if small is first else second.rm_from)
        x, y, pad = float(np.interp(at, sta, lxy[:, 0])), float(np.interp(at, sta, lxy[:, 1])), 0.25 * small.scale
        side = int(np.argmin([abs(x - b[0]), abs(y - b[1]), abs(x - b[2]), abs(y - b[3])]))
        w = b[side] + (pad if side < 2 else -pad)
        seg = LineString([(w, b[1]), (w, b[3])] if side % 2 == 0 else [(b[0], w), (b[2], w)]).intersection(both)
        return None if seg.length <= 0 else (seg, (min(max(x, seg.bounds[0]), seg.bounds[2]), min(max(y, seg.bounds[1]), seg.bounds[3])))
    # where the two outlines cross (a shared stretch of edge counts by its middle)
    cross = mine.exterior.intersection(theirs.exterior)
    pts = []
    for g in getattr(cross, "geoms", [cross]):
        if g.is_empty:
            continue
        q = g if g.geom_type == "Point" else g.interpolate(0.5, normalized=True)
        if all(q.distance(o) > 1.0 for o in pts):
            pts.append(q)
    bx0, by0, bx1, by1 = both.bounds
    if len(pts) == 2:
        seg = LineString([pts[0].coords[0], pts[1].coords[0]])
    else:  # frames stacked edge to edge: across the middle of the strip, square to the way the sheets run
        dx, dy = ocx, ocy
        if (second is other) is False:
            dx, dy = -dx, -dy
        my = (by0 + by1) / 2
        mx = (bx0 + bx1) / 2
        seg = LineString([(bx0, my), (bx1, my)]) if abs(dy) >= abs(dx) else LineString([(mx, by0), (mx, by1)])
    if seg.length <= 0:
        return None
    # where the river crosses the line (the tag goes away from it)
    lo, hi = sorted((s0 + 5280.0 * second.rm_from, s0 + 5280.0 * first.rm_to))
    ss = np.linspace(lo - 1000.0, hi + 1000.0, 120)
    xy = np.column_stack([np.interp(ss, sta, lxy[:, 0]), np.interp(ss, sta, lxy[:, 1])])
    river = LineString(xy)
    hit = river.intersection(seg)
    px, py = (hit.centroid.x, hit.centroid.y) if not hit.is_empty else seg.interpolate(0.5, normalized=True).coords[0]
    return seg, (px, py)


def limits_end(line: list, floods: list, dam: tuple[float, float], least_ft: float = 1000.0) -> float:
    """The river mile where the limits end while the river goes on for `least_ft` or more: the end of the model. 0 when they do not."""
    import shapely

    if len(line) < 2 or not floods:
        return 0.0
    fr = Frame(*dam)
    xy = fr.xy(line)
    sta = _stations(xy)
    s = np.arange(0.0, sta[-1], 25.0)
    wide = shapely.transform(shapely.union_all([g for f in floods for g in _geoms(f)]), fr.xy)
    inside = np.flatnonzero(shapely.contains_xy(wide, np.interp(s, sta, xy[:, 0]), np.interp(s, sta, xy[:, 1])))
    if not len(inside) or sta[-1] - s[inside[-1]] < least_ft:
        return 0.0
    return max(float(s[inside[-1]]) - float(project_to_line(fr.xy([dam]), xy, sta)[0][0]), 0.0) / 5280.0


def _model_end(sheet: Sheet, layers: Layers, fr: Frame, lxy: np.ndarray, sta: np.ndarray, s0: float):
    """(line across the flood, the river's point on it) where the HEC-RAS model ends, if this sheet shows it: the limits stop there, the flood does not."""
    import shapely
    from shapely.geometry import LineString, Point
    from shapely.ops import substring

    from . import sections as XS

    s = s0 + 5280.0 * layers.model_end
    if not layers.model_end or sheet.access or s > sta[-1]:
        return None
    x, y = float(np.interp(s, sta, lxy[:, 0])), float(np.interp(s, sta, lxy[:, 1]))
    gw, gh = sheet.ground_ft
    if abs(x) > gw / 2 or abs(y) > gh / 2:
        return None
    wide = shapely.union_all([XS._local(g, fr) for sid in layers.printed for g in _geoms(layers.floods.get(sid))])
    if layers.end_line and not layers.end_road and (last := LineString(fr.xy(layers.end_line))).distance(Point(x, y)) <= LAST_NEAR_FT:
        # a line square to the stream ran through the middle of the flood in West Virginia: the last cross section stands turned there, from high ground to high ground
        at = [last.project(Point(q)) for q in shapely.get_coordinates(shapely.intersection(last, wide.buffer(LAST_BESIDE_FT)))]
        if at and max(at) - min(at) > 1.0:
            return substring(last, min(at), max(at)), (x, y)
    seg = next((q for q in (XS.across(s - back, lxy, sta, wide) for back in (0.0, 100.0, 250.0, 500.0)) if q is not None), None)
    return None if seg is None else (LineString(seg), (x, y))


def open_ends(goes_on: dict[str, list[dict]], printed: list[str]) -> list[dict]:
    """The stretches of the printed limits where the model ends and the flood goes on, one for each place: line (lon/lat), river_mile, depth_ft and what the dam's failure adds (adds_ft,
    all of the depth in a fair-weather flood)."""
    from shapely.geometry import shape

    out: list[dict] = []
    for sid, f in sorted(((sid, f) for sid in printed for f in goes_on.get(sid, [])), key=lambda x: -x[1]["properties"]["length_ft"]):
        q, g = f["properties"], shape(f["geometry"])
        adds = 0.0 if sid.endswith("no_breach") else q["depth_ft"] if q.get("rise_ft") is None else q["rise_ft"]
        same = next((x for x in out if g.interpolate(0.5, normalized=True).distance(shape({"type": "LineString", "coordinates": x["line"]})) < 1e-3), None)  # within 300 ft or so
        if same is None:
            out.append({"line": f["geometry"]["coordinates"], "river_mile": q["river_mile"], "length_ft": q["length_ft"], "depth_ft": q["depth_ft"], "adds_ft": adds, "limits": [sid]})
        else:
            same.update(depth_ft=max(same["depth_ft"], q["depth_ft"]), adds_ft=max(same["adds_ft"], adds), limits=same["limits"] + [sid] * (sid not in same["limits"]))
    return out


def _open_ends(ax, sheet: Sheet, layers: Layers, fr: Frame, placed: list) -> bool:
    """Dash the limit where the model ends and the flood goes on, with a tag past it. Whether there is one on this sheet."""
    import shapely
    from shapely.geometry import LineString, Point, box

    gw, gh = sheet.ground_ft
    page, u, any_, tagged = box(-gw / 2, -gh / 2, gw / 2, gh / 2), sheet.scale, False, []
    for x in layers.goes_on if not sheet.access else []:
        whole = LineString(fr.xy(x["line"]))
        for g in shapely.get_parts(whole.intersection(page)):
            if g.length < 0.1 * u:
                continue
            any_ = True
            ax.plot(*np.asarray(g.coords).T, **OPEN_END, zorder=9)
            if g.length < 0.4 * u or any(g.distance(q) < 1.5 * u for q in tagged):
                continue
            if whole.project(Point(g.coords[0])) > whole.project(Point(g.coords[-1])):
                g = g.reverse()
            for lab in ("THE MODEL ENDS HERE, THE FLOOD GOES ON", "THE FLOOD GOES ON"):
                half, hh = (len(lab) * 0.063 + 0.1) * u / 2, 0.1 * u  # 7 pt bold, with its box
                for t in (0.5, 0.35, 0.65, 0.2, 0.8):
                    a, b = (np.asarray(g.interpolate(np.clip(t * g.length + e, 0.0, g.length)).coords[0]) for e in (-half, half))
                    way = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
                    out = np.array([way[1], -way[0]])  # past the flood, which lies to the left of its outline
                    c = np.asarray(g.interpolate(t, normalized=True).coords[0]) + (hh + 0.06 * u) * out
                    ex, ey = abs(way[0]) * half + abs(way[1]) * hh + 0.04 * u, abs(way[1]) * half + abs(way[0]) * hh + 0.04 * u
                    r = (c[0] - ex, c[1] - ey, c[0] + ex, c[1] + ey)
                    if r[0] > -gw / 2 and r[2] < gw / 2 and r[1] > -gh / 2 and r[3] < gh / 2 and not any(not (r[2] < q[0] or r[0] > q[2] or r[3] < q[1] or r[1] > q[3]) for q in placed):
                        break
                else:
                    continue
                placed.append(r)
                tagged.append(g)
                turn = float(np.degrees(np.arctan2(way[1], way[0])))
                ax.text(*c, lab, ha="center", va="center", rotation=(turn + 90) % 180 - 90, rotation_mode="anchor", fontsize=7, weight="bold", color=OPEN_END["color"], zorder=9,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
                break
    return any_


def _match_line(ax, sheet: Sheet, tags: tuple[str, ...], seg, river_at: tuple, placed: list, color: str = "#f50057") -> None:
    """Draw a match line and its tag ("MATCH LINE: SEE SHEET n") on the line, beside the flood, clear of
    everything already placed; a shorter tag ("SEE SHEET n") where the long one has no room."""
    from shapely.geometry import LineString, Point

    gw, gh = sheet.ground_ft
    px, py = river_at
    q = np.asarray(seg.coords)[:, :2]
    ax.plot(q[:, 0], q[:, 1], color=color, lw=2.0, ls=(0, (6, 3)), zorder=9)
    k = int(np.argmax(np.hypot(*np.diff(q, axis=0).T)))  # the tag stands on the longest straight piece
    (x0, y0), (x1, y1) = q[k], q[k + 1]
    ang = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    if ang > 90:
        ang -= 180
    elif ang <= -90:
        ang += 180
    u = sheet.scale
    ca, sa = abs(np.cos(np.radians(ang))), abs(np.sin(np.radians(ang)))
    # the tag goes beside the flood rather than on it: the spots furthest from where the river crosses first
    tr = LineString([(x0, y0), (x1, y1)]).project(Point(px, py), normalized=True)
    spots = sorted(np.linspace(0.1, 0.9, 9), key=lambda t: -abs(t - tr))
    # a line hugging the page edge gets its tag just inside the page, beside the line
    ln = float(np.hypot(x1 - x0, y1 - y0)) or 1.0
    nx, ny = -(y1 - y0) / ln, (x1 - x0) / ln
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    if nx * (0 - mx) + ny * (0 - my) < 0:  # point the normal into the page
        nx, ny = -nx, -ny
    for lab in tags:
        half, hh = (len(lab) * 0.072 + 0.12) * u / 2, 0.12 * u  # 8 pt bold, with its box
        # the tag is turned along the line, so keep clear of its turned outline, plus a small margin
        ex, ey = ca * half + sa * hh + 0.05 * u, sa * half + ca * hh + 0.05 * u
        for t, off in [(t, off) for off in (0.0, hh + 0.08 * u) for t in spots]:
            lx, ly = x0 + t * (x1 - x0) + off * nx, y0 + t * (y1 - y0) + off * ny
            rect = (lx - ex, ly - ey, lx + ex, ly + ey)
            inside = rect[0] > -gw / 2 and rect[2] < gw / 2 and rect[1] > -gh / 2 and rect[3] < gh / 2
            if inside and not any(not (rect[2] < q[0] or rect[0] > q[2] or rect[3] < q[1] or rect[1] > q[3])
                                  for q in placed):
                placed.append(rect)
                ax.text(lx, ly, lab, ha="center", va="center", rotation=ang, rotation_mode="anchor", fontsize=8,
                        weight="bold", color=color, zorder=9,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
                return


def _wrap(text: str, width_in: float, fontsize: float, bold: bool = False) -> list[str]:
    import textwrap

    per = fontsize * (0.60 if bold else 0.54) / 72.0  # inches per character, approximate
    return textwrap.wrap(text, max(10, int(width_in / per)))


def _title_block(fig, sheet: Sheet, sheets: list[Sheet], layers: Layers, scenario: str, meta: dict, credit: str,
                 listed: list[str], shown: Optional[set] = None, untagged: int = 0) -> None:
    from shapely.geometry import LineString, box

    pw, ph = PAGE[sheet.orient]
    tb = fig.add_axes([MARGIN / pw, MARGIN / ph, (pw - 2 * MARGIN) / pw, (TITLE_H - 0.15) / ph])
    tb.set_xlim(0, pw - 2 * MARGIN)
    tb.set_ylim(0, TITLE_H - 0.15)
    tb.set_xticks([])
    tb.set_yticks([])
    W = pw - 2 * MARGIN
    n_det = sum(1 for s in sheets if s.kind == "detail")
    left = W * 0.38
    colw = left - 0.25
    title = tb.text(0.12, TITLE_H - 0.35, "EMERGENCY ACTION PLAN: INUNDATION MAP", fontsize=11, weight="bold")
    wide = title.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    title.set_fontsize(11 * min(1.0, colw / wide))
    y = TITLE_H - 0.60
    rows = [(f"{meta['dam']}" + (f" (NID {meta['nid']})" if meta.get("nid") else ""), 10, {}),
            (layers.flood_labels.get(scenario, scenario) if layers.screening else layers.rule_line, 8, {})]
    if layers.screening:
        rows.append(("SCREENING CORRIDOR, NOT AN INUNDATION MAP: HEC-RAS results not yet imported", 8,
                     {"color": "#b71c1c", "weight": "bold"}))
    else:
        grade = f" ({layers.level[0].lower()}{layers.level[1:].removesuffix(', not validated')})" if layers.level else ""
        rows.append(("Limits: HEC-RAS maximum depth over 0.1 ft. Times from the start of the breach, to 5 min. "
                     f"{'Both are approximate' if layers.confirmed else 'Both are approximate and not validated'}{grade}. Road crossings within the limits are assumed impassable. "
                     "Field verify structures.", 6.5, {}))
    if layers.cascade_line:
        rows.insert(2, (layers.cascade_line, 7.5, {"weight": "bold"}))
    for txt, fs, kw in rows:
        while layers.cascade_line and 5.5 < fs <= 6.5 and len(_wrap(txt, colw, fs, False)) > 2:
            fs -= 0.25  # the line about the second dam takes the room of a third one here
        for line in _wrap(txt, colw, fs, bool(kw.get("weight")))[:4]:
            tb.text(0.12, y, line, fontsize=fs, **kw)
            y -= fs * 1.25 / 72.0
        y -= 0.025 if layers.cascade_line else 0.06
    tb.text(0.12, 0.12, f"DRAFT for PE review. Prepared {meta.get('prepared', date.today().isoformat())} with OpenEAP.",
            fontsize=7, color="#444")
    # legend. A sheet of cut-off homes may lie clear of the flood: it lists only the limits that cross it.
    page = box(*sheet.bbox())

    def here(geoms) -> bool:
        return not sheet.access or any(g.intersects(page) for g in geoms)

    if layers.screening or not layers.printed:
        style = STYLE["flood_screening"] if layers.screening else STYLE["flood"]
        handles = [Patch(**{k: v for k, v in style.items() if k in ("fc", "ec", "alpha", "lw", "ls")},
                         label="Screening corridor" if layers.screening else "Inundated area")
                   ] if here(_geoms(layers.floods.get(scenario))) else []
    else:
        handles = [Line2D([], [], color=layers.limit_style.get(sid, {}).get("color", "#e53935"), lw=2.0,
                          ls=LINESTYLE.get(layers.limit_style.get(sid, {}).get("style", "solid"), "-"),
                          label=layers.flood_labels.get(sid, sid)) for sid in layers.printed
                   if here(_geoms(layers.floods.get(sid)))]
    # point symbols: only those on this sheet (all of them when the caller does not say)
    on = (lambda key: True) if shown is None else (lambda key: key in shown)
    if len(layers.line) < 2 or here([LineString(layers.line)]):
        handles.append(Line2D([], [], **STYLE["line"], label="Flow path (NHDPlus)"))
    if shown is not None and "section" in shown:
        handles.append(Line2D([], [], color="black", lw=1.3, label=f"Cross section (elevations: {layers.sections[0]['datum']})"))
    if shown is not None and "goes_on" in shown:
        handles.append(Line2D([], [], **OPEN_END, label="Model ends, the flood goes on"))
    for key, h in (("dam", Line2D([], [], marker="^", color="#d50000", ls="none", ms=9, label="Dam")),
                   ("dam:fails", Line2D([], [], marker="^", color=DAM_COLOR[True], mec="black", ls="none", ms=8,
                                        label="Dam that fails too")),
                   ("dam:holds", Line2D([], [], marker="^", color=DAM_COLOR[False], mec="black", ls="none", ms=8,
                                        label="Other dam")),
                   ("road crossing", Line2D([], [], marker="s", color="#fdd835", mec="black", ls="none", ms=6,
                                            label="Road crossing")),
                   ("railroad crossing", Line2D([], [], marker="P", color="#fdd835", mec="black", ls="none", ms=6,
                                                label="Rail crossing")),
                   ("facility", Line2D([], [], marker="*", color="#ec407a", mec="black", ls="none", ms=9,
                                       label="Critical facility"))):
        if on(key) and (shown is not None or not key.startswith("dam:")):
            handles.append(h)
    if (layers.screening or not layers.printed) and on("buildings"):
        handles.append(Line2D([], [], marker="s", color="#ff7043", mec="#bf360c", ls="none", ms=4,
                              label="Building (FEMA)"))
    elif any(b.get("impacted") for b in layers.buildings or []) and on("buildings"):
        handles.append(Line2D([], [], marker="s", color="#d50000", mec="white", ls="none", ms=4,
                              label="Impacted structure"))
    if layers.impacts is not None:
        words = ({"impacted": "Property in the corridor", "access": "Dry, access may be cut"} if layers.screening
                 else STATUS_LABEL)
        for st in ("impacted", "access"):
            if shown is not None and f"property:{st}" in shown:
                c = STATUS_COLOR[st]
                handles.append(Line2D([], [], marker="o", color=c, mec="black", ls="none", ms=4, label=words[st])
                               if sheet.kind == "index" else
                               Patch(fc=(*matplotlib.colors.to_rgb(c), 0.25), ec=c, lw=1.5, label=words[st]))
        for kind, lab in (("closed", "Road in the corridor" if layers.screening else "Road under water"),
                          ("cut", "Dry road, no way out")):
            if shown is not None and f"road:{kind}" in shown:
                handles.append(Line2D([], [], **ROAD_STYLE[kind], label=lab))
    if layers.parcels:
        handles.append(Patch(fc="none", ec="#9e9e9e", label="Tax parcel"))
    rx = W * 0.70
    notes: list[str] = []
    if listed:
        txt = "Numbered places: " + "; ".join(f"{i}. {t}" for i, t in enumerate(listed, 1))
        notes = _wrap(txt, rx - 0.15 - left - 0.2, 6)
        most = 3 if untagged else 4
        if len(notes) > most:
            notes = _wrap(" ".join(notes[:most])[:-30] + " ... (all in the location table)", rx - 0.15 - left - 0.2, 6)[:most]
    if any(k.startswith("property:") for k in shown or ()) and sheet.kind == "detail":
        note = "Numbers beside the outlines: impacted property table in the EAP."
        groups = "neighborhoods" in shown
        if groups:
            note += " A neighborhood under one label: numbers on the interactive map."
        if untagged:
            note += f" {untagged} had no room here (see the interactive map)."
        if untagged or groups or not listed:
            notes += _wrap(note, rx - 0.15 - left - 0.2, 6)
    if notes:
        tb.text(left + 0.1, 0.05, "\n".join(notes), fontsize=6, va="bottom")
    # the legend fills what is left of its box: the largest type that fits it, in one column where two are too wide. In the PDF its letters are up to 4% wider than measured here, where they stand on the grid of a screen: on upright sheets made on
    # Windows it reached the edges of its box
    foot = 0.05 + len(notes) * 6 * 1.22 / 72 + 0.03 if notes else 0.03
    room = (rx - 0.15 - left - 0.1, TITLE_H - 0.15 - foot - 0.03)
    for fs, gap, bar, columns in ((7.5, 0.5, 3.0, 2), (6.8, 0.45, 3.0, 2), (6.2, 0.3, 2.6, 2), (5.8, 0.25, 2.2, 2), (6.2, 0.3, 2.6, 1), (5.4, 0.2, 1.8, 2), (5.6, 0.12, 2.2, 1), (5.0, 0.12, 1.6, 2)):
        leg = tb.legend(handles=handles, loc="center", bbox_to_anchor=((left + rx - 0.15) / 2 / W,
                                                                       (foot + room[1] / 2) / (TITLE_H - 0.15)),
                        ncol=columns, fontsize=fs, labelspacing=gap, frameon=False, columnspacing=1.0, handletextpad=0.5,
                        handlelength=bar, borderpad=0.0, borderaxespad=0.0)
        ext = leg.get_window_extent(fig.canvas.get_renderer())
        if 1.04 * ext.width / fig.dpi <= room[0] and ext.height / fig.dpi <= room[1]:
            break
    # sheet number, scale, sources
    tb.text(rx, TITLE_H - 0.38, (f"INDEX SHEET (sheets 1 to {n_det})" if sheet.kind == "index"
                                 else f"SHEET {sheet.number} OF {n_det}"), fontsize=11, weight="bold")
    tb.text(rx, TITLE_H - 0.62, f"Scale 1 in = {sheet.scale:,} ft (11 x 17 print)", fontsize=8.5)
    where = f"{sheet.rm_from:.1f} to {sheet.rm_to:.1f}" if f"{sheet.rm_from:.1f}" != f"{sheet.rm_to:.1f}" else f"{sheet.rm_to:.1f}"
    tb.text(rx, TITLE_H - 0.80, f"Homes that lose road access, near river mile {where}" if sheet.access else
            f"River miles {where} below the dam", fontsize=8.5 if not sheet.access or W > 12 else 7.5)
    srcs = [credit or "Imagery: none available", "Flow path: USGS NHDPlus (NLDI)", "Roads: Census TIGER/Line",
            "Bridges: FHWA NBI", "Buildings: FEMA USA Structures", "Facilities: USGS National Structures Dataset"]
    if layers.parcels:
        srcs.append(meta.get("parcel_credit") or "Parcels: county or state tax parcels")
    # one source a line while they fit under the river miles, else run together, in smaller type if need be
    for fs, together in ((6, False), (6, True), (5.4, True), (4.8, True)):
        lines = _wrap(". ".join(srcs) + ".", W - rx - 0.1, fs) if together else [
            ln for t in srcs for ln in _wrap(t, W - rx - 0.15, fs)]
        if len(lines) * fs * 1.22 / 72 <= TITLE_H - 0.80 - 0.06 - 0.08:
            break
    tb.text(rx, 0.08, "\n".join(lines), fontsize=fs, va="bottom", color="#333")
    for x in (left, rx - 0.15):
        tb.axvline(x, color="black", lw=0.8)


def write_pdf(path: Path, sheets: list[Sheet], layers: Layers, scenario: str, meta: dict,
              imagery: Optional[Callable] = None, img_dir: Optional[Path] = None, stem: str = "",
              drawn: Callable[[int], None] = lambda n: None) -> list[Path]:
    """All sheets for one scenario into one PDF; JPEG copies (for the Word document) when img_dir is given. drawn: called with the number of
    sheets that are ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    # pages are written uncompressed and compressed in jpeg_images: undoing matplotlib's lossless image compression
    # takes several seconds a page
    with plt.rc_context({"pdf.compression": 0}), PdfPages(path) as pdf:
        for n, sh in enumerate(sheets, 1):
            fig = draw_sheet(sh, sheets, layers, scenario, meta, imagery)
            pdf.savefig(fig, dpi=DPI)
            if img_dir is not None:
                img_dir.mkdir(parents=True, exist_ok=True)
                p = img_dir / f"{stem or scenario}_{'index' if sh.kind == 'index' else f'sheet{sh.number:02d}'}.jpg"
                fig.savefig(p, dpi=110, pil_kwargs={"quality": 85, "optimize": True})
                imgs.append(p)
            plt.close(fig)
            drawn(n)
    jpeg_images(path)
    return imgs


def jpeg_images(path: Path, quality: int = 80) -> None:
    """Store the aerial imagery in the PDF as JPEG (matplotlib stores it lossless: about 6 MB a sheet, against
    about 0.5 MB). Text and lines stay vector. Skipped if pypdf is not installed."""
    try:
        from pypdf import PdfWriter
    except ImportError:
        return
    w = PdfWriter(clone_from=str(path))
    done = set()
    for page in w.pages:
        for im in page.images:  # matplotlib shares one image dictionary across pages: convert each image once
            ref = getattr(im.indirect_reference, "idnum", None)
            if ref in done:
                continue
            done.add(ref)
            if im.image is not None and im.image.width * im.image.height > 250_000:
                im.replace(im.image.convert("RGB"), quality=quality)
        page.compress_content_streams()
    tmp = path.with_suffix(".tmp.pdf")
    w.write(str(tmp))
    tmp.replace(path)
