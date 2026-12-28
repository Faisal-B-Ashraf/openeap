"""A terrain file of the engineer's own, held against the stream in the national lidar before anything runs.

HEC-RAS takes a terrain as it comes: meters for feet, levels on another datum, a map projection that puts the valley beside the river. It finished all 16 models of the lab with their ground in meters. OpenEAP did the same:
from a file in meters it built a valley without its road banks, and a file that ended after a mile and a half cut the model short, both without a word. So the HEC-RAS list looks at the file as soon as its name is there.
Where it does not fit, the list says what is wrong and asks how to take it. Where the file ends before the model does, the national lidar goes on."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..research import downstream as DS
from ..research.place import toward
from . import ground as G
from .hms_model import HecError

NONE = "none"  # no file: the national lidar
AS_IS, METERS, LIDAR = "as_is", "meters", "lidar"  # how to take the file. Else: the feet to add to its levels
CELL_FT = 30.0  # of the ground beside the river, for finding out where the valley of the file lies
PIECE_FT = 4000.0  # of the river, looked at in one go: a survey with cells of 3 ft can have a billion of them
FAR_FT = 600.0  # how far beside the river the valley is looked for
LEVEL_FT = 1.0  # two datums that are closer to each other than this change no flood that matters
EVEN, EVEN_FT = 0.35, 2.0  # the same everywhere: at eight of ten places the difference is within this part of its middle, and within so many feet of it
OFF_FT = 5.0  # a file that is off by more than this, now up and now down, shows other ground. The bed of a stream under its water lies 1 to 5 ft below what the lidar sees
TOP_FT = 30_000.0  # no ground is higher: a "no data" that the file does not call so
FEW = 4  # places to compare at, at least


@dataclass(frozen=True)
class Look:
    """What a terrain file shows where the lidar has the stream."""
    kind: str = ""  # what does not fit: meters, level, beside, other
    says: str = ""
    lift_ft: float = 0.0  # to be added to its levels, so that they are the lidar's
    places: int = 0  # cross sections below the dam where the two were compared
    gone: tuple = ()  # the river miles of those where the file has no ground


def path(run, name: Any) -> Optional[Path]:
    """The file that a value on the list names. None: the national lidar."""
    name = str(name).strip().strip('"')
    if name.lower() in (NONE, ""):
        return None
    f = Path(name)
    return f if f.is_absolute() else run.project.path(name)


def usable(run, name: str) -> None:
    """Raises ValueError with what is wrong with a file that is no terrain."""
    f = path(run, name)
    if f is None:
        return
    if not f.is_file():
        raise ValueError(f"The terrain file {f} is not there")
    import rasterio

    try:
        with rasterio.open(f) as r:
            crs = r.crs
    except (rasterio.errors.RasterioError, OSError) as e:
        raise ValueError(f"{f.name} can't be read as a terrain, a GeoTIFF for example ({str(e)[:200]})") from None
    if crs is None:
        raise ValueError(f"{f.name} does not say which map projection it has. Set it in the program that the file comes from, or in RAS Mapper or QGIS, and save it again")


def mark(run, v: dict) -> Optional[str]:
    """What tells this file from another one under the same name: its size and pieces from all of it. None: no file of the user's."""
    f = path(run, v.get("terrain_file", NONE))
    if f is None or v.get("terrain_use") == LIDAR or not f.is_file():
        return None
    size = f.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(f, "rb") as r:
        for at in np.unique(np.linspace(0, max(size - 65536, 0), 64).astype(int)):
            r.seek(int(at))
            h.update(r.read(65536))
    return h.hexdigest()[:12]


# ------------------------------------------------------------------ the look


_seen: OrderedDict = OrderedDict()  # the page asks for the list at every click


def look(run, reach, f: Path, epsg: int, miles: float) -> Look:
    s = f.stat()
    key = (str(f), s.st_mtime_ns, s.st_size, epsg, round(miles, 2), run.project.datum_offset_ft, hashlib.sha256(repr((reach.line, [(x["river_mile"], x["ground_ft"]) for x in reach.sections])).encode()).hexdigest())
    if key not in _seen:
        _seen[key] = _look(run, reach, f, epsg, miles)
        while len(_seen) > 16:
            _seen.popitem(last=False)
    return _seen[key]


def _look(run, reach, f: Path, epsg: int, miles: float) -> Look:
    rows = [x for x in reach.sections if x["river_mile"] <= miles + 0.05] or reach.sections[:2]
    known = np.array([x["ground_ft"] for x in rows], float)
    river = _River(run, reach)
    has = _lowest(river, f, rows, float(known.min()))
    ok = np.isfinite(has)
    gone = tuple(x["river_mile"] for x, there in zip(rows, ok) if not there)
    if not ok.any():
        return Look("other", f"{f.name} has no ground at the river below the dam. It may be another place, or its map projection is wrong.", 0.0, 0, gone)
    if ok.sum() < FEW:
        return Look(places=int(ok.sum()), gone=gone)
    has, known = has[ok], known[ok]
    n, as_feet, as_meters = len(has), _off(has - known), _off(has / G.FT - known)
    if as_feet > 2.0 and as_meters < 0.2 * as_feet:
        k = int(np.argsort(known)[n // 2])
        return Look(METERS, f"The levels in {f.name} are in meters: at {n} places along the river they are {float(np.median(has / known)):.3f} of the lidar's, {has[k]:,.0f} where the lidar has {known[k]:,.0f} ft. "
                    "OpenEAP turns them into feet.", 0.0, n, gone)
    if (q := _beside(river, f, epsg, miles, rows, float(known.min()))) is not None:
        way = toward((0.0, 0.0), (q["east_ft"], q["north_ft"]))
        return Look("beside", f"The valley in {f.name} lies about {math.hypot(q['east_ft'], q['north_ft']):,.0f} ft {way} of the river in the lidar: moved back by that much, its ground is {q['lower_ft']:.1f} ft lower under the river. "
                    "So the file seems to have another map projection than it says, such as NAD 27 for NAD 83, and the dam, the roads and the homes would stand on the wrong ground.", 0.0, n, gone)
    d = has - known
    mid, low, high = float(np.median(d)), *(float(x) for x in np.percentile(d, (10, 90)))
    if abs(mid) > LEVEL_FT and max(high - mid, mid - low) <= min(EVEN * abs(mid), EVEN_FT):
        lift = round(-mid, 1)
        own = run.project.datum_offset_ft
        return Look("level", f"The ground in {f.name} lies {abs(mid):.1f} ft {'above' if mid > 0 else 'below'} the lidar's at {n} places along the river, and nearly the same everywhere ({min(abs(low), abs(high)):.1f} to {max(abs(low), abs(high)):.1f} ft). "
                    "So its levels seem to be on another datum than NAVD 88, " + ("the one of the dam's papers, which lies as far from NAVD 88." if own and abs(own - lift) <= 0.3 else "NGVD 29 or one of the project's own."), lift, n, gone)
    if _off(d) > OFF_FT:
        return Look("other", f"The ground in {f.name} is {_off(d):,.0f} ft off the lidar's in the middle of {n} places along the river, more at some and less at others ({low:+,.0f} to {high:+,.0f} ft). It may be an image, a surface with the trees and "
                    "roofs on it, or another place.", 0.0, n, gone)
    return Look("", (f"At {n} places along the river it lies {abs(mid):.1f} ft {'above' if mid > 0 else 'below'} the lidar in the middle." if abs(mid) > 0.1 else f"It has the levels of the lidar at {n} places along the river.") + (" That is how the bed of a stream lies under its water, which the lidar does not see through." if mid < -LEVEL_FT else ""),
                0.0, n, gone)


def _off(d: np.ndarray) -> float:
    return float(np.median(np.abs(d)))


class _River:
    """The stream on the map below the dam, as the research counts along it."""

    def __init__(self, run, reach):
        d = run.project.dam
        self.fr = DS.Frame(d.longitude, d.latitude)
        self.xy = self.fr.xy(reach.line)
        self.sta = DS._stations(self.xy)
        self.s0 = float(DS.project(self.fr.xy([(d.longitude, d.latitude)]), self.xy, self.sta)[0][0])

    def across(self, x: dict) -> np.ndarray:
        """[lon, lat] of the places where the research looked for the streambed of this cross section."""
        c, along = DS._point_at(self.xy, self.sta, self.s0 + x["station_ft"], DS.VALLEY_HALF_FT)
        half = 1000.0 if x.get("channel_searched_wider") else 300.0
        return np.asarray(self.fr.lonlat(c + np.arange(-half, half + 1.0, DS.STEP_FT)[:, None] * np.array([-along[1], along[0]])))

    def down(self, miles: float, step: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
        """([lon, lat], river miles) of points down the river to there."""
        s = np.arange(self.s0, max(min(self.s0 + miles * DS.FT_PER_MI, self.sta[-1]), self.s0 + step), step)
        return np.asarray(self.fr.lonlat(np.column_stack([np.interp(s, self.sta, self.xy[:, k]) for k in (0, 1)]))), (s - self.s0) / DS.FT_PER_MI


def _lowest(river: _River, f: Path, rows: list[dict], known: float) -> np.ndarray:
    """The lowest ground of the file at the places of each cross section where the research looked for the streambed. NaN where the file has none."""
    import rasterio
    from pyproj import Transformer

    at = [river.across(x) for x in rows]
    with rasterio.open(f) as r:
        x, y = (np.asarray(q) for q in Transformer.from_crs(4326, r.crs, always_xy=True).transform(*np.vstack(at).T))
        b = r.bounds
        inside = np.isfinite(x) & np.isfinite(y) & (x > min(b.left, b.right)) & (x < max(b.left, b.right)) & (y > min(b.bottom, b.top)) & (y < max(b.bottom, b.top))
        z = np.full(len(x), np.nan)
        z[inside] = [float(q[0]) for q in r.sample(np.column_stack((x, y))[inside], 1)]
        if r.nodata is not None:
            z[z == r.nodata] = np.nan
    z = clean(z, known)
    ends = np.cumsum([0, *(len(q) for q in at)])
    out = np.full(len(rows), np.nan)
    for i, (a, e) in enumerate(zip(ends, ends[1:])):
        if np.isfinite(z[a:e]).mean() > 0.5:
            out[i] = np.nanmin(z[a:e])
    return out


def _beside(river: _River, f: Path, epsg: int, miles: float, rows: list[dict], known: float) -> Optional[dict]:
    """Where the valley of the file lies beside the river, or None."""
    from pyproj import Transformer
    from shapely.geometry import LineString

    from ..expert import geometry

    lonlat, mile = river.down(min(miles, rows[-1]["river_mile"]))
    xy = np.column_stack(Transformer.from_crs(4326, epsg, always_xy=True).transform(*lonlat.T))
    if len(xy) < 3:
        return None
    cells: dict[tuple, float] = {}
    n = max(int(PIECE_FT / 50.0), 2)
    for i in range(0, len(xy) - 1, n):
        line = LineString(xy[i:i + n + 1])
        try:
            g = clean_ground(G.from_file(f, line.buffer(FAR_FT + 100.0), epsg, CELL_FT, lowest=True), known)
        except ValueError:  # the file has nothing there
            continue
        r, c = np.nonzero(np.isfinite(g.z))
        x, y = g.x0 + (c + 0.5) * CELL_FT, g.y1 - (r + 0.5) * CELL_FT
        cells.update(zip(zip(x.tolist(), y.tolist()), g.z[r, c].tolist()))
    if len(cells) < 50:
        return None
    q = geometry.beside(np.array(list(cells)), np.array(list(cells.values())), np.column_stack((xy, mile)), [{"mile": x["river_mile"], "ground_ft": x["ground_ft"]} for x in rows], most=FAR_FT)
    return q if geometry.lies_beside(q) else None


# ------------------------------------------------------------------ on the list, and in the model


def ask(s, run, reach, epsg: int, miles: float) -> None:
    """The look at the user's own file, on the HEC-RAS list: a word on it, and where it does not fit the question how to take it."""
    v = s.var("terrain_file")
    f = path(run, v.value)
    if f is None:
        return
    x = look(run, reach, f, epsg, miles)
    v.why = f"Your own file. {x.says}".strip() if not x.kind else "Your own file. It does not fit the national lidar as it is: see the next line."
    if x.gone and x.places:
        v.why += f" It has no ground at {len(x.gone)} of {len(x.gone) + x.places} cross sections of the river ({_miles(x.gone)}). There the national lidar goes on."
    if not x.kind:
        return
    keep = {AS_IS: "Take the file as it is"}
    if x.kind == METERS:
        s.add("terrain_use", "The levels in your terrain file", METERS, x.says, kind="choice", choices={METERS: "They are in meters: turn them into feet", AS_IS: "They are in feet: take them as they are"})
        return
    moved = {f"{x.lift_ft:+.1f}": f"{'Raise' if x.lift_ft > 0 else 'Lower'} its levels by {abs(x.lift_ft):.1f} ft, to the lidar's"} if x.kind == "level" else {}
    choices = {**moved, LIDAR: "Leave it out and take the national lidar", **keep}
    s.add("terrain_use", "Your terrain file does not fit the national lidar. How should it be taken?", next(iter(choices)), x.says, kind="choice", ask=True, choices=choices)


def _miles(at: tuple) -> str:
    return f"mile {at[0]:g}" if len(at) == 1 else f"mile {at[0]:g} to {at[-1]:g}"


def clean(z: np.ndarray, known: float) -> np.ndarray:
    """The file's levels without what stands for "no data" in it and is not called so: huge numbers, and 0 far above the sea. known: the lowest streambed in the lidar."""
    return np.where(~np.isfinite(z) | (z <= -1000.0) | (np.abs(z) > TOP_FT) | ((z == 0.0) & (known > G.SHORE_FT)), np.nan, z)


def clean_ground(g: G.Ground, known: float) -> G.Ground:
    g.z = clean(g.z, known).astype("float32")
    if np.isnan(g.z).all():
        raise ValueError("no ground")
    return g


def ground(run, v: dict, area, epsg: int, lidar) -> Optional[G.Ground]:
    """The terrain over the area from the user's file, taken the way the list says, with the national lidar (lidar(): fetches it) where the file has none. None: no file."""
    f = path(run, v.get("terrain_file", NONE))
    how = str(v.get("terrain_use", AS_IS))
    if f is None or how == LIDAR:
        return None
    if not f.exists():
        raise HecError(f"The terrain file {f} is not there.")
    from .ras_scene import Reach

    reach = Reach.of(run)
    known = min(float(x["ground_ft"]) for x in reach.sections)
    try:
        g = clean_ground(G.from_file(f, area, epsg, float(v["terrain_ft"])), known)
    except ValueError as e:
        raise HecError(f"The terrain file {f.name} can't be used: {e if str(e) != 'no ground' else 'it does not cover the valley below the dam'}.") from None
    if how == METERS:
        g.z = g.z / np.float32(G.FT)
    elif how != AS_IS:
        g.z = g.z + np.float32(float(how))
    return _filled(run, reach, v, area, f, g, lidar)


def _filled(run, reach, v: dict, area, f: Path, g: G.Ground, lidar) -> G.Ground:
    import shapely

    r, c = np.nonzero(np.isnan(g.z))
    if not len(r):
        return g
    inside = shapely.contains_xy(area, g.x0 + (c + 0.5) * g.step, g.y1 - (r + 0.5) * g.step)
    if not inside.any():
        return g
    share = 1.0 - inside.sum() * g.step**2 / area.area  # of the valley that the file has
    try:
        rest = lidar()
    except (HecError, ValueError, OSError) as e:
        lonlat, mile = _River(run, reach).down(float(v["length_mi"]), 200.0)
        from pyproj import Transformer

        bare = np.isnan(g.at(np.column_stack(Transformer.from_crs(4326, g.epsg, always_xy=True).transform(*lonlat.T))))
        if not bare.any():
            return g
        raise HecError(f"The terrain file {f.name} has no ground at the river from mile {mile[bare][0]:.1f} on, and the national lidar, which would go on there, can't be had: {str(e).rstrip('.')}.") from None
    x, y = g.x0 + (np.arange(g.z.shape[1]) + 0.5) * g.step, g.y1 - (np.arange(g.z.shape[0]) + 0.5) * g.step
    X, Y = np.meshgrid(x, y)
    other = rest.at(np.column_stack((X.ravel(), Y.ravel()))).reshape(g.z.shape)
    gap = np.isnan(g.z)
    seam = ~gap & (np.pad(gap, 1)[:-2, 1:-1] | np.pad(gap, 1)[2:, 1:-1] | np.pad(gap, 1)[1:-1, :-2] | np.pad(gap, 1)[1:-1, 2:]) & np.isfinite(other)
    g.z = np.where(gap, other, g.z).astype("float32")
    if share > 0.995:  # a few cells at the edge
        return g
    step = f" Where the two meet, they are {float(np.median(np.abs(g.z - other)[seam])):.1f} ft apart in the middle." if seam.any() else ""
    g.said = f"Your terrain file {f.name} has the ground of {100 * share:.0f}% of the valley. The national lidar fills the rest.{step}"
    return g
