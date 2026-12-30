"""Cross sections that somebody surveyed, taken into the ground of the model.

A table (.csv) with one row for each point: the section it belongs to, where it is, and its level in feet NAVD88. From bank to bank the surveyed bed replaces the water that the lidar shows there, and between two sections the bed is part of the
one and part of the other, along the stream. The rest of the valley stays the terrain's. So the 1D and the 2D model have the same river. Only what lies lower than the terrain is taken: a survey of the channel shows the ground under the water."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from shapely.geometry import LineString, Point

from .hms_model import HecError

NONE = "none"
COLUMNS = {"section": ("section", "xs", "cross section", "cross_section", "section_id", "id"), "x": ("x", "easting", "east", "longitude", "lon"), "y": ("y", "northing", "north", "latitude", "lat"),
           "z": ("elevation", "elevation_ft", "elev", "elev_ft", "z", "level")}
FAR_FT = 1000.0  # a survey farther from the river than this is of another place
LOWER_FT = 0.2  # the surveyed channel reaches as far to both sides as it lies this much below the terrain
OFF_FT = 1.5  # where the survey stands on dry ground, it may lie this much beside the terrain, in the middle of its points. Else its datum is another one
FEWEST_DRY = 4
BACK_AND_FORTH = 1.2  # the way along a section's points in the order of the table, against the way from one end to the other


@dataclass
class Section:
    name: str
    points: np.ndarray  # x, y in the file's own coordinates, and the level


def path(run, v: dict) -> Optional[Path]:
    name = str(v.get("survey_file", NONE)).strip().strip('"')
    if name.lower() in ("", NONE):
        return None
    f = Path(name)
    return f if f.is_absolute() else run.project.path(name)


def read(f: Path) -> list[Section]:
    """Raises ValueError with what is wrong with the table, in words for its owner."""
    if not f.is_file():
        raise ValueError(f"The file {f} with the surveyed sections is not there")
    raw = f.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    first = text.split("\n", 1)[0]
    rows = csv.DictReader(io.StringIO(text), delimiter=max(",;\t", key=first.count))
    have = {str(k).strip().lower(): k for k in rows.fieldnames or []}
    names = {k: next((have[x] for x in xs if x in have), None) for k, xs in COLUMNS.items()}
    if missing := [xs[0] for k, xs in COLUMNS.items() if names[k] is None]:
        raise ValueError(f"{f.name} has no column {' and none '.join(missing)}. It needs four: section, x, y and elevation (feet NAVD88), with one row for each surveyed point")
    out: dict[str, list] = {}
    for i, r in enumerate(rows, 2):
        if not any(str(q or "").strip() for q in r.values() if not isinstance(q, list)):
            continue
        try:
            p = [float(str(r[names[k]]).replace(",", "")) for k in ("x", "y", "z")]
        except ValueError:
            raise ValueError(f"Line {i} of {f.name} has something that is no number: {', '.join(str(r[names[k]]) for k in ('x', 'y', 'z'))}") from None
        if not np.isfinite(p).all():
            raise ValueError(f"Line {i} of {f.name} has something that is no number")
        out.setdefault(str(r[names["section"]] or "").strip(), []).append(p)
    if short := [k for k, p in out.items() if len(p) < 3]:
        raise ValueError(f"Section {short[0]} in {f.name} has fewer than three points")
    if len(out) < 2:
        raise ValueError(f"{f.name} has {len(out) or 'no'} cross section{'' if len(out) == 1 else 's'}. At least two are needed, because the bed between them is taken from both")
    return [Section(k, _in_order(np.array(p, float))) for k, p in out.items()]


def _in_order(p: np.ndarray) -> np.ndarray:
    """The points of a section from one end to the other. Some tables have them as they were shot, or by their level: from row to row the way goes back and forth then. A section with a bend in it keeps its order."""
    way = lambda q: float(np.hypot(*np.diff(q[:, :2], axis=0).T).sum())  # noqa: E731
    off = p[:, :2] - p[:, :2].mean(axis=0)
    across = p[np.argsort(off @ np.linalg.svd(off, full_matrices=False)[2][0], kind="stable")]
    return across if way(p) > BACK_AND_FORTH * way(across) else p


def usable(run, name: str) -> None:
    if (f := path(run, {"survey_file": name})) is not None:
        read(f)


def mark(run, v: dict) -> Optional[str]:
    """What tells this survey from another one under the same name. None: there is none."""
    f = path(run, v)
    return hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f is not None and f.is_file() else None


def placed(run, v: dict, river: np.ndarray, to) -> list[tuple[float, Section]]:
    """The sections on the river of the model, (feet below the dam, section with its points in the model's feet), from the dam down."""
    f = path(run, v)
    if f is None:
        return []
    line, out, off = LineString(river), [], 0
    try:
        sections = read(f)
    except ValueError as e:
        raise HecError(f"{e}.") from None
    for x in sections:
        p = x.points.copy()
        if (np.abs(p[:, 0]) <= 180.0).all() and (np.abs(p[:, 1]) <= 90.0).all():
            p[:, 0], p[:, 1] = to.transform(p[:, 0], p[:, 1])
        far = line.distance(Point(*p[np.argmin(p[:, 2]), :2]))
        if far > FAR_FT:
            off += 1
            continue
        if (gap := float(np.hypot(*np.diff(p[:, :2], axis=0).T).max())) > FAR_FT:
            raise HecError(f"Two neighboring points of section {x.name} in {f.name} lie {gap:,.0f} ft apart. Perhaps two places on the river have the same section name in the table: each needs one of its own. If it is one long section, add a point between the two.")
        s = line.project(Point(*p[np.argmin(p[:, 2]), :2]))
        a, b = (np.array(line.interpolate(k).coords[0]) for k in (max(s - 100.0, 0.0), min(s + 100.0, line.length)))
        if (b - a)[0] * (p[-1] - p[0])[1] - (b - a)[1] * (p[-1] - p[0])[0] > 0:  # HEC-RAS wants them from left to right, looking down the river
            p = p[::-1]
        if 0.0 < s < line.length:
            out.append((float(s), Section(x.name, p)))
    if len(out) < 2:
        raise HecError(f"{off or 'All'} of the {len(sections)} surveyed cross sections in {f.name} lie more than {FAR_FT:,.0f} ft from the river of this model, or beyond its ends. The coordinates have to be longitude and latitude, or feet in the "
                       "model's own map projection (the EPSG code on the HEC-RAS list).")
    return sorted(out, key=lambda q: q[0])


def beside(run, v: dict) -> str:
    """What belongs to the words of into() where the project has a HEC-RAS model of the river, too."""
    from .their_model import mark as theirs

    if not theirs(run):
        return ""
    return " But this project has a HEC-RAS model of the river too. Where that one has cross sections, " + ("they count and not the survey." if v.get("method") == "1d" else "the deeper one of the two channels counts.")


def span(run, v: dict, river: np.ndarray, to) -> Optional[tuple[float, float]]:
    """From where to where along the river the bed is surveyed."""
    got = placed(run, v, river, to)
    return (got[0][0], got[-1][0]) if got else None


def into(run, ground, river: np.ndarray, v: dict, to) -> str:
    """Cut the surveyed channel into the terrain. Returns what to say, "" where there is no survey."""
    from .ras_cover import channel_line
    from .their_model import TheirReach, TheirSection
    from .their_model import into_ground as cut_in

    got: list[Any] = placed(run, v, river, to)
    if not got:
        return ""
    sections, dry, deep = [], [], []
    for _, x in got:
        p = x.points
        sta = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
        fine = np.unique(np.r_[sta, np.arange(0.0, sta[-1], ground.step)])
        z = np.interp(fine, sta, p[:, 2])
        under = ground.at(np.column_stack([np.interp(fine, sta, p[:, k]) for k in (0, 1)])) - z
        wet, i = np.nan_to_num(under, nan=0.0) > LOWER_FT, int(np.argmin(z))
        a = b = i
        while a > 0 and wet[a]:
            a -= 1
        while b < len(fine) - 1 and wet[b]:
            b += 1
        out = np.r_[under[0], under[:a], under[b + 1:], under[-1]]  # its two ends stand on the banks, or at the water's edge
        dry += out[np.isfinite(out)].tolist()
        if b - a < 2:
            continue
        deep.append(float(np.nanmax(under[a:b + 1])))
        sections.append(TheirSection(x.name, p[:, :2], sta, p[:, 2], (float(fine[a]), float(fine[b])), [(0.0, float(v["channel_n"]))], (0.0, 1.0, 0.0), []))
    if len(dry) >= FEWEST_DRY and abs(off := float(np.median(dry))) > OFF_FT:
        raise HecError(f"The surveyed cross sections stand {abs(off):.1f} ft {'below' if off > 0 else 'above'} the terrain also at their ends and where the ground is dry, in the middle of {len(dry)} places. Their levels probably belong to another datum: they have "
                       "to be in feet NAVD88.")
    if len(sections) < 2:
        return "The surveyed cross sections do not lie below the terrain at the stream, so they change nothing: the terrain has that channel already."
    line = channel_line(ground, river)
    cut_in(ground, [TheirReach("", "", sections, line)])
    left = len(read(path(run, v))) - len(got)
    return (f"The riverbed from mile {got[0][0] / 5280:.2f} to mile {got[-1][0] / 5280:.2f} comes from {len(got)} surveyed cross sections, up to {max(deep):.1f} ft below what the terrain shows. Between two of them it is part of the one and part "
            "of the other." + (f" {left} more in your table {'lies' if left == 1 else 'lie'} over {FAR_FT:,.0f} ft from the river or beyond the ends of this model, and {'is' if left == 1 else 'are'} left out." if left else ""))
