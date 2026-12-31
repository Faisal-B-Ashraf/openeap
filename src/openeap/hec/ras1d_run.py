"""Run the 1D HEC-RAS model (ras1d.py) and read its results the way the 2D ones are read (ras_read.py): cross sections stand in for cells, and
between two sections the water surface slopes evenly from one to the other."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon

from .. import progress
from ..plain import take_away
from . import falls, kept_runs, kept_tables, ras1d_files, ras_files, ras_read, ras_run, road_tables, timing
from .hms_model import HecError
from .ras1d import FALLS_FT, Scene1D, Stretches, between, side_valleys, stays_of, switching
from .ras_read import BASE, HYDRO, LEVELS, SERIES, Mesh, Plan, _attr, _num, headwater, hydrograph, structures, volume_error

FURTHER = (1.0, 1.8, 3.0)  # how much further than the list says a section may go for high ground, one look after the other
FEW = 0.05  # where the water rises above the ends of only so many of them, they get longer for the full runs without another look
WORST_WS_FT, WORST_VOLUME_PCT = 0.5, 2.0  # past these errors a finished run counts as unstable
MADE_PCT = 0.5  # and past this one a run is not taken as it is where the volume error comes from the cells of the finite volume solver: 195 unaltered runs of 65 dams stayed under 0.3%
LOST_FT = 10.0  # and past this one the highest water of a first look means nothing. At a dam in West Virginia one missed by 66 ft, and the cross sections made for it were 13 miles long
CLOSER = 2  # so often the cross sections may be put closer together where the flow swings, for all runs of a model
WORST_SWINGS = 1.0  # and so it does when the flow at a section jumps up and down by more than this many times its flood in all: about five times by a fifth of it. Calm runs stay under 0.7
LOOK_CLOSER = 0.3  # from this part of it on the check for swings has a look, too: what a shorter interval can calm is not left to the user
RIM_PASSED = 4  # a flood with two peaks passes the rim of still ground four times. Where the water does so more often, that ground switches on and off
SAME_FT = 0.05  # the highest water of all steps and of the ones written to the file is the same, up to this much
AT_RIM_FT = 0.25  # so close to such a rim the water stands at it
RIM_FT = 1000.0  # and this far above and below such a place it then stays still as well
START_HR = 0.25  # in this time HEC-RAS's first guess of the water in the river gives way to the storm's flow
UNSETTLED, SETTLES_LONGER = 0.2, 4.0  # a flow this far off at the start, against the largest there later, asks for so many times the hours to settle


def _text(v) -> str:
    return (v.decode(errors="replace") if isinstance(v, bytes) else str(v)).strip()


def read(hdf: Path, sid: str, sc: Scene1D, trigger: Optional[float] = None) -> Plan:
    """One finished plan. trigger: the level right above the dam that starts the breach, for a file that does not say when it did."""
    import h5py

    try:
        with h5py.File(hdf, "r") as f:
            at = f["Geometry/Cross Sections/Attributes"][()]
            rs = [_text(x["RS"]) for x in at]
            order = [rs.index(x.rs) for x in sc.valley]
            t = f[f"{SERIES}/Time"][()].astype(float) * 24.0
            xs = f[f"{SERIES}/Cross Sections"]
            wse, q = xs["Water Surface"][()].astype(float), xs["Flow"][()].astype(float)
            for i, level in ras_read.above_roads(f).items():
                wse[:, i] = np.fmax(wse[:, i], level)
            blind, uncounted = ras_read.no_cells(f), ras_read.uncounted(f)
            pool = f[f"{SERIES}/{LEVELS}"][()][:, 0].astype(float)
            below = rs.index(sc.sections[1].rs)
            fine = f.get(f"{HYDRO}/Cross Sections/Cross Section Attributes")
            named = [_text(x[2]) for x in fine[()]] if fine is not None else []
            dam = next((k for k in f.get(f"{HYDRO}/Inline Structures") or {} if k.split()[-1] == sc.dam_rs), "")
            often = (hydrograph(f, f"Inline Structures/{dam}/Structure Variables", 0) if dam else None) or \
                (hydrograph(f, "Cross Sections/Flow", named.index(rs[below])) if rs[below] in named else None) or (t, q[:, below], pool)
            above = headwater(f.get(f"{HYDRO}/Inline Structures/{dam}/Structure Variables")) if dam else None
            br, width, there = None, None, pool
            lines = f.get(f"{SERIES}/Inline Structures")
            for k in lines or {}:
                g = lines[k]
                if k.split()[-1] == sc.dam_rs and hasattr(g, "keys") and "Structure Variables" in g:
                    seen = headwater(g["Structure Variables"])
                    there = seen if seen is not None and len(seen) == len(t) else pool
                if k.split()[-1] == sc.dam_rs and hasattr(g, "keys") and "Breaching Variables" in g:
                    b = g["Breaching Variables"]
                    width = np.nan_to_num(b[()][:, 2].astype(float))
                    br = _num(_attr(b, "Breach at Time (Days)")) * 24.0
            stations = {k.split()[-1]: g for k, g in (f.get(f"{SERIES}/Inline Structures") or {}).items()}
            across = {k: x for k, x in structures(f, stations).items() if k != sc.dam_rs}
            s = f["Results/Unsteady/Summary"]
            _, err, says = volume_error(f)
            took, ws_err, left = _attr(s, "Computation Time Total", ""), _num(_attr(s, "Maximum WSEL Error")), ras_read.unsolved(f)
            top = f.get(f"{BASE}/Summary Output/Cross Sections/Maximum Water Surface")
            top = top[()].astype(float) if top is not None and top.shape == (2, len(rs)) else None
    except (KeyError, ValueError) as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} does not hold what is expected: {e}") from None
    except OSError as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} cannot be read ({e}).") from None
    if trigger is not None and (br is None or not np.isfinite(br)):
        up = np.flatnonzero(there >= trigger - 0.005)
        br = float(t[up[0]]) if len(up) else None
    wse, q = wse[:, order], q[:, order]
    n = len(order)
    pairs = np.column_stack((np.arange(n - 1), np.arange(1, n)))
    mesh = Mesh(sc.cells, np.array([x.low for x in sc.valley]), pairs, np.ones(n - 1), np.ones(n, bool))
    wse = np.fmax(wse, mesh.low)
    if top is not None:
        seen, when = wse.max(axis=0), top[1][order] * 24.0
        when = np.where((when >= 0) & (when <= t[-1] + 1e-6) & (seen <= top[0][order] + SAME_FT), when, t[wse.argmax(axis=0)])
        high = np.fmax(top[0][order], seen)
    else:
        high, when = wse.max(axis=0), t[wse.argmax(axis=0)]
    return Plan(sid, mesh, t, wse, high, when, q, often[1], often[2], br, width, q[:, -1], err, ws_err, str(took or ""), dam_hr=often[0], hec_volume_pct=says, structures=across,
                at_dam=float(np.nanmax(above if above is not None else there)), unsolved=left, no_cells=blind,
                uncounted=uncounted)


def unseen_ponds(runs, scene) -> list[str]:
    """The roads above which the water can stand feet higher than these runs say: the stream falls steeply under them, and this version of HEC-RAS does not write the levels in its solver's cells
    (ras_read.above_roads). A road that stands in the model as a weir has its own headwater."""
    return [k.way.road.name for k in scene.nodes if not k.inline and k.up.bed > k.down.bed + FALLS_FT] if any(r.no_cells for r in runs) else []


def settle(pl: Plan, first: list[float]) -> None:
    """Take out the start of a sunny-day run, where water that HEC-RAS had put into the river too high or held back drains away. While the flow at a
    section falls from the start, down to its first flow or until it rises again (the flood is there), the section keeps the water level and the
    flow of the end of that fall."""
    for i, q in enumerate(first):
        f = pl.face_flow[:, i]
        up = f > np.minimum.accumulate(f) + 0.02 * abs(f[0])  # a pond that settles can send water up the river for a moment
        k = int(f[:int(up.argmax()) if up.any() else len(f)].argmin())
        there = f[:k + 1] <= 1.15 * q + 1.0
        k = int(there.argmax()) if there.any() else k
        _from(pl, i, k)


def skip_start(pl: Plan) -> None:
    """Take the first quarter of an hour out of a storm: the water of HEC-RAS's first guess that runs off then is not the flood."""
    k = int(np.searchsorted(pl.t_hr, pl.t_hr[0] + START_HR))
    for i in range(pl.wse.shape[1] if 0 < k < len(pl.t_hr) else 0):
        _from(pl, i, k)


def unsettled(pl: Plan, first: list[float]) -> Optional[int]:
    """The section where the river is furthest from its first flow when the clock starts, if that is far enough to spoil the flood there. A pond that HEC-RAS filled too high takes many
    hours to run down."""
    q = np.abs(pl.face_flow)
    later = q[pl.t_hr - pl.t_hr[0] > START_HR].max(axis=0) if pl.t_hr[-1] - pl.t_hr[0] > START_HR else q.max(axis=0)
    off = np.abs(q[0] - first) / np.maximum(later, 0.1 * float(np.abs(pl.dam_flow).max()))
    i = int(off.argmax())
    return i if off[i] > UNSETTLED else None


def _from(pl: Plan, i: int, k: int) -> None:
    """Section i keeps the flow and the water level of output k until then."""
    if k:
        pl.face_flow[:k, i], pl.wse[:k, i] = pl.face_flow[k, i], pl.wse[k, i]
        if pl.top_hr[i] < pl.t_hr[k]:
            j = int(pl.wse[:, i].argmax())
            pl.top[i], pl.top_hr[i] = pl.wse[j, i], pl.t_hr[j]


def _seam(sides) -> float:
    """How wide the seam can be between the ground of the sections and the pixels of the water beside them: a pixel whose middle lies between the sections counts as theirs, and the part of it that lies outside belongs to neither."""
    return 0.8 * sides.step + 0.5


def _seamless(area, sides):
    """The ground of the sections and that of the water beside them as one, without the seam."""
    if sides.ground.is_empty:
        return area
    both, w = area.union(sides.ground), _seam(sides)
    closed = both.buffer(w / 2, join_style="mitre").buffer(-w / 2, join_style="mitre")
    return shapely.unary_union([both, closed.intersection(sides.ground.buffer(w)).difference(sides.closed)])


class Depth1D:
    """The highest water of one plan over the terrain grid. Low ground that the water does not reach from the river stays dry. tide: as in ras_read.Depth."""

    def __init__(self, pl: Plan, ground, sc: Scene1D, tide: Optional[float] = None):
        self.pl, self.ground, self.sc, self.tide = pl, ground, sc, tide
        v = sc.valley
        self.area = shapely.unary_union([between(p, q).buffer(0.5) for p, q in zip(v[:-1], v[1:])])
        s = self.step = ras_read.pixel_ft(self.area, ground)
        x0, y0, x1, y1 = self.area.bounds
        x0, y1 = x0 - 2 * s, y1 + 2 * s
        self.between = Stretches(v, x0, y1, s, (int(np.ceil((y1 - y0) / s)) + 2, int(np.ceil((x1 - x0) / s)) + 2))
        self.stream = LineString(sc.river_line[2:])
        self._limit = None
        # Beyond the ends of the sections the water of a side valley stands as high as the river where it comes in. The model has that water as storage only,
        # so its ground is added to the map here.
        self.sides = side_valleys(v, pl.top, ground, sc.past, sc.dam_line, foot=True, stays=stays_of(pl, v))
        self.area = _seamless(self.area, self.sides)

    def _onto(self, xy, drawn=None) -> np.ndarray:
        """The points, and for one that lies just beside the ground of the model the nearest place on it. Between the sections' ground and the water beside it runs a seam of a few feet that belongs to neither of the two grids, and the
        drawn line of the flood (drawn) has its corners rounded. In Kentucky a bridge lay in the seam, and the plan had it as not reached by a flood that stood 24 ft over it."""
        p = np.array(xy, float).reshape(-1, 2)
        has = lambda q: (self.between.of(q)[0] >= 0) | shapely.contains_xy(self.sides.ground, q[:, 0], q[:, 1])  # noqa: E731
        lost = np.flatnonzero(~has(p))
        lost = lost[np.any([shapely.contains_xy(g, p[lost, 0], p[lost, 1]) for g in (self.area, drawn) if g is not None], axis=0)]
        for r in max(_seam(self.sides), 2 * self.step) * np.linspace(0.2, 1.0, 5) if len(lost) else ():
            for a in np.arange(8) * np.pi / 4:
                q = p[lost] + r * np.array([np.cos(a), np.sin(a)])
                ok = has(q)
                p[lost[ok]] = q[ok]
                lost = lost[~ok]
        return p

    def cell(self, xy) -> np.ndarray:
        """The nearest cross section to each point, -1 outside the model."""
        p = self._onto(xy, self.limit())
        i, f = self.between.of(p)
        out = np.where(i < 0, -1, i + (f > 0.5))
        up = (i < 0) & shapely.contains_xy(self.sides.ground, p[:, 0], p[:, 1])
        if up.any():
            out[up] = self.sides.at(self.sides.cell, p[up])
        return out

    def surface(self, p: np.ndarray) -> np.ndarray:
        p = self._onto(p)
        i, f = self.between.of(p)
        k = np.maximum(i, 0)
        z = self.pl.top[k] * (1 - f) + self.pl.top[np.minimum(k + 1, len(self.pl.top) - 1)] * f
        z = np.where(i < 0, np.nan, z - self.sides.lower(p))
        up = (i < 0) & shapely.contains_xy(self.sides.ground, p[:, 0], p[:, 1])
        if up.any():
            z[up] = self.sides.at(self.sides.high, p[up])
        return z

    def at(self, xy) -> np.ndarray:
        p = np.asarray(xy, float).reshape(-1, 2)
        d = self.surface(self._onto(p, self.limit())) - self.ground.at(p)
        wet = shapely.contains_xy(self.limit().buffer(self.step), p[:, 0], p[:, 1])
        return np.where(self.cell(p) < 0, np.nan, np.where(wet, np.nan_to_num(np.fmax(d, 0.0)), 0.0))

    def limit(self, least: float = ras_read.WET_FT):
        if self._limit is None:
            wet = ras_read.draw_limit(self.area, self.ground, lambda p: self.surface(p) - ras_read.no_flood(self.ground, self.tide, p), least, 50.0)
            near = self.stream.buffer(max(4 * self.step, 30.0))
            keep = [g for g in shapely.get_parts(wet) if g.intersects(near)]
            self._limit = shapely.unary_union(keep) if keep else MultiPolygon()
        return self._limit


class Places1D:
    def __init__(self, pl: Plan, built, river: np.ndarray, toe: float):
        self.pl = pl
        self.s = np.array([x.s for x in built.scene.valley])
        self.depth, self.sea = Depth1D(pl, built.ground, built.scene, built.tide), built.sea

    def first(self) -> int:
        return 0

    def near(self, s: float) -> int:
        return int(np.argmin(np.abs(self.s - s)))

    def flow(self, s: float) -> np.ndarray:
        """The flow at a distance below the dam. A flood never carries more at one section than at both of its neighbors, so a short jump of the solution there is cut off."""
        i, q = self.near(s), self.pl.face_flow
        return np.minimum(q[:, i], np.nanmax(q[:, [i - 1, i + 1]])).astype(float) if 0 < i < q.shape[1] - 1 else q[:, i].astype(float)

    def ends(self):
        """The dam, the model's last cross section from end to end and the open water that it reaches into: the flood's outline is cut there on purpose, and the maps have words for it. Not all of the ground past the model's end:
        beside that section the outline is cut at it, too, and nothing on the map said so. In Michigan the flood of a creek stood on the plain of the river that it runs into, and was drawn there with straight shores of half a mile."""
        w = max(4 * self.depth.step, 60.0)
        return shapely.unary_union([self.depth.sides.behind.buffer(w), LineString(self.depth.sc.valley[-1].line[[0, -1]]).buffer(w), self.sea.buffer(w)])

    def beside(self, s: float, crest=()) -> tuple[int, int]:
        """The cross sections next to a road, above and below it, without one that stands on its bank. The ones after them can stand 700 ft away."""
        near = 1.0 if np.count_nonzero(np.abs(self.s - s) <= 1.0) < 2 else 0.1  # two of them are no bank's: they stand on both sides of something thin in FEMA's model
        up, down = np.flatnonzero(self.s < s - near), np.flatnonzero(self.s > s + near)
        return int(up[-1]) if len(up) else 0, int(down[0]) if len(down) else len(self.s) - 1


def over_the_ends(pl: Plan, sc: Scene1D) -> list[int]:
    """The cross sections whose end the water rises above."""
    return [i for i, x in enumerate(sc.valley) if pl.top[i] > min(x.z[0], x.z[-1]) + 0.05]


class Swings(Exception):
    """The flow swung, or water came out of nothing, and another model can calm it. where: from where to where (feet below the dam) the cross sections can stand closer together. rims: where ground beside the
    stream switches on and off. water: HEC-RAS made or lost water there."""

    def __init__(self, why: str, where: Optional[tuple[float, float]] = None, rims: Sequence[tuple[float, float]] = (), water: bool = False):
        super().__init__(why)
        self.where, self.rims, self.water = where, list(rims), water


class Held(Exception):
    """HEC-RAS holds too much water above blocked roads, and they can stand in the model as weirs across the river instead. roads: see road_tables.held_up."""

    def __init__(self, roads: list):
        super().__init__(", ".join(k.way.road.name for k, _ in roads))
        self.roads = roads


def errors(r: Plan, scene, look: bool = False) -> list[tuple[float, str]]:
    """What is wrong with a finished run: (how large it is against what is allowed, words for it)."""
    swing, at = (0.0, 0) if look else swings(r)  # a first look is only there for the highest water. Its sections can still be so short that the flood stands over their ends
    left = 0.0 if look else float(np.nan_to_num(r.unsolved.pct))  # the finite volume solver tells this only in its log
    return [(r.ws_error_ft / WORST_WS_FT, f"a water surface error of {r.ws_error_ft:.2f} ft"), (abs(r.volume_error_pct) / WORST_VOLUME_PCT, f"a volume error of {abs(r.volume_error_pct):.2f}%"),
            (swing / WORST_SWINGS, f"a flow that jumps up and down {_so_far(scene.valley[at].s)} below the dam"),
            (left / ras_read.UNSOLVED_PCT["1d"][0], f"{left:.{0 if left >= 1 else 1}f}% of its steps left before the water levels had settled")]


def swings(pl: Plan) -> tuple[float, int]:
    """(how much the flow jumps up and down, as a part of its peak; the number of the section) where it does so most."""
    more = _swinging(pl)
    return float(more.max()), int(more.argmax())


def _swinging(pl: Plan) -> np.ndarray:
    return ras_read.swinging(pl.face_flow, pl.t_hr)


def asked_about(hdf: Path) -> bool:
    """Whether the check for flows that go up and down within minutes would ask the user about this run. It measures them another way: at a dam in Pennsylvania 1.3 times the flood, where the
    measure above, which leaves out all that one section does alone, said 0.7."""
    from ..expert import case, checks

    try:
        return any(f.severity != "note" for f in checks.swings(checks.Exam(case.read_ras(hdf))))
    except (OSError, KeyError, IndexError, ValueError, TypeError):  # the check says so itself when it looks at all runs
        return False


def _another_fits(some: Sequence, closest_ft: float) -> bool:
    """Whether another section can stand between two of these neighbors. None is put between two of FEMA's own (their_model.py): in South Carolina the whole model was made and run again for nothing."""
    theirs = [getattr(x, "theirs", None) is not None for x in some]
    return any(b.s - a.s > 1.5 * closest_ft and not (theirs[i] and theirs[i + 1]) for i, (a, b) in enumerate(zip(some, some[1:])))


def sparse(pl: Plan, scene, closest_ft: float) -> Optional[tuple[float, float]]:
    """From where to where (feet below the dam) the flow swings, where the cross sections there can still stand closer together. A small flood in a narrow stream fills its flat banks within a few
    inches. Where the stream also falls by more than about a foot between two sections, HEC-RAS lets that place open and close again and again: in Nebraska 280 to 650 cfs, for hours."""
    more, s = _swinging(pl), np.array([x.s for x in scene.valley])
    if len(more) != len(s) or more.max() <= WORST_SWINGS:
        return None
    a = b = int(more.argmax())
    while a > 0 and more[a - 1] > 0.25 * more.max():
        a -= 1
    while b < len(s) - 1 and more[b + 1] > 0.25 * more.max():
        b += 1
    a, b = max(a - 1, 0), min(b + 1, len(s) - 1)
    return (float(s[a]), float(s[b])) if _another_fits(scene.valley[a:b + 1], closest_ft) else None


def made_pct(pl: Plan) -> float:
    """How much water the finite volume solver made or lost in its own cells, in percent of all. 0 for a run without them: HEC-RAS's own account (hec_volume_pct) can name some percent where nothing is wrong."""
    return abs(pl.volume_error_pct) if pl.hec_volume_pct != pl.volume_error_pct and np.isfinite(pl.volume_error_pct) else 0.0


def makes_water(hdf: Path, scene, pl, closest_ft: float) -> Optional[tuple[float, float]]:
    """From where to where (feet below the dam) HEC-RAS made or lost most of that water, where the cross sections there can still stand closer together. Right below a closed road in Indiana a stretch of
    34 ft ran empty under a free jump of the water. 3,400 cfs came there and 4,400 went on for ten minutes: 1.1% of all the water, whatever the interval. With closer sections above and below it was gone."""
    import h5py

    with h5py.File(hdf, "r") as f:
        made, much, rs = ras_read.made_between(f), abs(volume_error(f)[0]), [_text(x["RS"]) for x in f["Geometry/Cross Sections/Attributes"][()]]
    if made is None:
        return None
    s, own = [x.s for x in scene.valley], np.abs([0.0 if x.rs in pl.side_inflows else made[rs.index(x.rs)] for x in scene.valley[:-1]])  # a side stream's water would look the same
    i = int(own.argmax())
    a, b = max(i - 1, 0), min(i + 2, len(s) - 1)
    return (float(s[a]), float(s[b])) if own[i] > 0.5 * much and _another_fits(scene.valley[a:b + 1], closest_ft) else None


def rims(pl: Plan, scene) -> list[tuple[float, float]]:
    """From where to where (feet below the dam) the flow swings because ground beside the stream begins and stops carrying it. HEC-RAS lets such ground (still.py) carry flow with all of its depth as soon as the
    water stands over its rim. The level falls for that, the ground is still again, and so on. At a dam in Ohio a flood of 82,000 cfs jumped between 9,000 and 380,000 cfs there, whatever the interval, the solver
    and the distance of the cross sections, and its highest water came out 6 to 17 ft too high over a quarter of a mile."""
    more, s = _swinging(pl), np.array([x.s for x in scene.valley])
    if len(more) != len(s) or more.max() <= WORST_SWINGS:
        return []
    loud = np.flatnonzero(more > 0.25 * WORST_SWINGS)
    places = [g for g in np.split(loud, np.flatnonzero(np.diff(loud) > 1) + 1) if any(_passed(pl.wse[:, i], scene.valley[i]) > RIM_PASSED or _at_the_rim(pl.face_flow[:, i], pl.wse[:, i], scene.valley[i]) for i in g)]
    return [(float(s[g[0]]) - RIM_FT, float(s[g[-1]]) + RIM_FT) for g in places]


def _passed(level: np.ndarray, x) -> int:
    """How often the water at a cross section passes the rim of ground that begins to carry flow there."""
    if not (tops := switching(x)):
        return 0
    over = level[:, None] > np.array(tops)
    return int((over[1:] != over[:-1]).sum(axis=0).max())


def _at_the_rim(flow: np.ndarray, level: np.ndarray, x) -> bool:
    """Whether the flow at a cross section jumps back and forth while the water stands right at such a rim. The water can pass it and fall back within seconds, and the results are a minute apart: below a dam in Indiana (IN00578) the
    flow jumped between 16,000 and 150,000 cfs for four hours, and by the results the water passed the rim four times."""
    if not (tops := switching(x)):
        return False
    step, off = np.diff(flow), np.abs(level[:, None] - np.array(tops)).min(axis=1)
    back = np.where(step[1:] * step[:-1] < 0, np.minimum(np.abs(step[1:]), np.abs(step[:-1])), 0.0)
    there = np.minimum(np.minimum(off[1:-1], off[2:]), off[:-2]) < AT_RIM_FT
    return bool(back[there].sum() > 0.5 * back.sum() > 0.0)


def another_way_may_help(why: str) -> bool:
    """Whether another solver or step can do what this one could not. None can where HEC-RAS refuses the data or does not start."""
    why = why.lower()
    return "refused the data" not in why and any(x in why for x in ("unstable", "failed to run", "did not finish the plan in", "stood still"))


def _so_far(ft: float) -> str:
    return f"{ft:,.0f} ft" if ft < 1000 else f"{ft / 5280:.1f} miles"


def words(how: tuple[str, float]) -> str:
    return f"{'finite volume' if how[0] == 'fv' else 'finite difference'} at {how[1]:g} s"


def attempts(v: dict, sheet) -> list[tuple[str, float]]:
    """(solver, interval) to try one after the other; a value the user set stays."""
    from .ras_settings import STEPS

    mine, step = str(v["solver"]), float(v["step_s"])
    steps = [step] if sheet.var("step_s").changed else [step, max([x for x in STEPS if x <= step / 3] or [STEPS[0]])]
    solvers = [mine] if sheet.var("solver").changed else [mine, "fv" if mine == "fd" else "fd"]
    return list(dict.fromkeys((m, x) for m in solvers for x in steps))


def after_look(allowed: list[tuple[str, float]], ways: list[tuple[str, float]], quick: tuple[str, float]) -> list[tuple[str, float]]:
    """The ways to compute the real runs, best first. allowed: all that may be tried; ways: what a first look has left of them, the one that worked first; quick: the one it began with.
    What was not stable in the look comes last. It is not given up: the cross sections are longer now, and another flood may do with it."""
    left = [x for x in ways if x in allowed] if ways[0] != quick else []
    return left + [x for x in allowed if x not in left]


def _ends(name: str, step: road_tables.Step) -> str:
    if step.shut is not None:
        return f"HEC-RAS's table for {name} holds {step.shut[0]:,.0f} cfs with the water as high as in this flood, and the road's own crest lets {step.shut[1]:,.0f} cfs over by the weir formula. So hardly any of the flood gets over that road."
    return f"HEC-RAS's table for {name} ends at {step.lo:,.0f} cfs, and {'up to ' if step.hi > 2 * step.lo else ''}{step.hi:,.0f} cfs come to it. Past its end HEC-RAS guesses the water above the road."


def _broken_off(hdf: Path, sc, first: list[float]) -> list:
    """road_tables.broken_off for a run that HEC-RAS did not finish. Its result file can be missing or cut short."""
    said = hdf.with_suffix(".computeMsgs.txt")
    try:
        return road_tables.broken_off(hdf, sc, first, said.read_text(encoding="cp1252", errors="replace") if said.exists() else "")
    except (OSError, KeyError):
        return []


def compute(prog, prj: Path, i: int, pl, b, tries: list[tuple[str, float]], timeout_s: float, say: Callable[[str], None], look: bool = False, longer: bool = False,
            closest_ft: float = 0.0, still: bool = False, weirs: bool = False, stands: Optional[Callable[[Plan], bool]] = None, same_tables: bool = False) -> Plan:
    """One plan with the first way of computing it that works; `tries` is left starting there, for the plans after it. When none works cleanly, the finished
    run with the smallest errors is kept, and the checks tell the user about them. look: only for a first look at the water levels, so errors up to five
    times larger will do. longer: give the river more time to settle where it needs it. closest_ft: raise Swings where the flow swings between sections that stand further apart than this.
    still: and where it swings because ground beside the stream switches on and off. weirs: raise Held where HEC-RAS holds too much water above blocked roads.
    stands: only for a flow that is held (held.py): whether its levels have come to rest. Then they solve HEC-RAS's equations, whatever was wrong with the steps before. same_tables: the roads keep the tables that they have."""
    from .ras_model import _interval

    def called(k, level: float) -> tuple[str, float]:
        """A road's name, and a level on the project's datum. The bridges of FEMA's own model have no road of ours."""
        return (k.way.road.name if hasattr(k, "way") else k.name), level - b.datum

    hdf, version = prj.with_suffix(f".p{i:02d}.hdf"), ras_run.version_text(prog)
    best: Optional[tuple[float, Plan, list, tuple]] = None  # how large its errors are against what is allowed, the run, the tries from there on, the model that it had (as_then)
    last: dict[str, float] = {}  # the volume error of the last run by solver
    allowed = 5.0 if look else 1.0
    tables = road_tables.Tries(b.scene, 0 if same_tables else road_tables.LOOK_TRIES if look else road_tables.TRIES)
    rounds, tries_up, never = 0 if look else falls.ROUNDS, falls.TRIES, set()  # of weirs at steep falls of the ground, of higher ones after HEC-RAS broke off, and the falls where one is wrong for this flood
    why, ways = "", list(tries)

    def as_then(roads: list, weirs_: dict, mark: str) -> None:
        """The model of the run that stays, for the floods after it, too. Another table for a bridge that came with a later try stayed in the model once. So in Indiana the design flood with the dam failing ran on another one than
        with the dam intact, and stood 2.6 ft lower above that bridge."""
        if kept_tables.mark(prj, pl.geometry) == mark:
            return
        tables.back(roads)
        _written_again(prj, b.scene, version, look)
        if weirs_ or pl.geometry > 1:
            falls.give(b.scene, pl, i, weirs_, prj, version)
        for n in {1, pl.geometry}:
            kept_tables.take(prj, n)

    def other_tables(new: list) -> None:
        _written_again(prj, b.scene, version, look)
        if pl.geometry > 1:
            falls.give(b.scene, pl, i, b.scene.falls[pl.sid], prj, version)
        progress.of(say).start("look" if look else pl.sid, timing.plan_s(b, pl, fresh=True))
        k, how, step = new[0]
        if step and step.ends:
            say(f"{_ends(called(k, 0.0)[0], step)} Running it again {how}")
        elif step and step.steady is not None:
            say("HEC-RAS's table for {} has FEMA's flow of".format(called(k, 0.0)[0]) + f" {step.lo:,.0f} cfs at a level of {step.level - b.datum:.1f} ft (project datum) above it. HEC-RAS's steady flow in FEMA's own model has it at "
                f"{step.steady - b.datum:.1f} ft. Running it again {how}")
        elif step:
            say("HEC-RAS's table for {} holds the water above it at a level of {:.1f} ft (project datum)".format(*called(k, step.level)) + f" from {step.lo:,.0f} to {step.hi:,.0f} cfs, about {step.over_ft:.1f} ft too high. "
                f"Running it again {how}")
        else:
            say(road_tables.said([called(q, 0.0)[0] for q, _, _ in new], how))

    def without(why: str) -> None:
        nonlocal rounds
        rounds = 0
        falls.give(b.scene, pl, i, {}, prj, version)
        progress.of(say).start(pl.sid, timing.plan_s(b, pl))
        say(f"HEC-RAS does not get through with weirs at the steep falls of the ground ({why[:200]}). Going back to the {pl.title.lower()} without them")

    try:
        while tries:
            solver, every = tries[0]
            _write(prog, prj, i, pl, b, solver, every)
            kept_tables.take(prj, pl.geometry)
            try:
                r, now = kept_runs.flood(prog, prj, i, timeout_s, say, lambda f: read(f, pl.sid, b.scene, pl.breach.trigger_elev if pl.breach else None))
                if now:  # else HEC-RAS's tables beside the model can be another geometry's
                    kept_tables.keep(prj, pl.geometry)
                first = ras1d_files.first_flows(b.scene, pl)[2:]
                far = unsettled(r, first) if longer and pl.one.warmup_hr else None
                if far is not None:
                    longer, was = False, pl.one.warmup_hr
                    pl.one = replace(pl.one, warmup_hr=SETTLES_LONGER * was)
                    progress.of(say).start(pl.sid, timing.plan_s(b, pl))
                    say(f"{b.scene.valley[far].s / 5280:.1f} miles below the dam the river had not settled after {was:g} hours: it carries {r.face_flow[0, far]:,.0f} cfs instead of {first[far]:,.0f} "
                        f"when the run starts. Running it again with {pl.one.warmup_hr:g} hours to settle")
                    continue
                if new := tables.passed_over(hdf):
                    other_tables(new)
                    continue
                # Of a flow that is held only what is left when the levels have come to rest: at its first moment a road can pass more than ever after, and that has nothing to do with its table
                flows = r.face_flow if stands is None else r.face_flow[int(np.searchsorted(r.t_hr, r.t_hr[-1] * 2 / 3)):]
                bad = road_tables.wrong(hdf, b.scene, flows, set() if look else None, 60.0 * float(np.diff(r.t_hr).min(initial=np.inf)), r.wse)
                r.wrong_tables = [(*called(k, steps[0].level), steps[0]) for k, steps, _ in bad]
                if new := tables.next(bad, None if look else r.wse):
                    other_tables(new)
                    continue
                if pl.sid == "sunny_day":
                    settle(r, first)
                elif not pl.one.warmup_hr:
                    skip_start(r)
                held = [] if look else road_tables.held_up(hdf, b.scene, r)
                if held and weirs:
                    raise Held(held)
                r.held_up = [(k.way.road.name, high) for k, high in held]
                there, own = [] if look else falls.seen(hdf, b.scene), b.scene.falls.get(pl.sid, {})
                for w in own.values():
                    w.stands = True
                more = falls.wanted(b.scene, there, own, never) if rounds else None
                if more is not None:
                    rounds, worst = rounds - 1, max((q for q in there if q.rs in more and q.rs not in own), key=lambda q: q.high_ft, default=None)
                    falls.give(b.scene, pl, i, more, prj, version)
                    progress.of(say).start(pl.sid, timing.plan_s(b, pl, fresh=True))
                    say((f"HEC-RAS holds the water above a steep fall of the ground {worst.high_ft:.1f} ft higher than the flow needs: {_so_far(worst.s)} below the dam, where the stream falls {worst.drop_ft:.0f} ft. "
                         if worst else "The flood covers a steep fall of the ground where a weir stands now. ")
                        + (f"Running this flood again with a low weir at {len(more)} such place{'s' if len(more) > 1 else ''}" if more else "Running this flood again without it"))
                    continue
                r.held_falls = [q for q in there if q.high_ft > road_tables.HELD_FT]
                off = errors(r, b.scene, look)
                if stands is not None and stands(r):
                    return r
                if own and max(k for k, _ in off) > allowed:
                    without(f"it finished with {' and '.join(x for k, x in off if k > allowed)}")
                    continue
                swing = off[2][0] * WORST_SWINGS
                sooner = any(m == solver and x < every for m, x in tries[1:])  # a shorter interval costs no more than the flood itself. Closer sections need HEC-RAS's tables of every road anew
                made = 0.0 if look else made_pct(r) / MADE_PCT
                spike = 0.0 if look else r.unsolved.spike_ft / ras_read.SPIKE_FT  # one level that is feet off at the height of the flood is no share of the steps worth a word, and still the highest water there
                bad, size = [x for k, x in off if k > allowed], max(made, spike, *(k for k, _ in off))
                if not bad and sooner and (made > 1 or spike > 1 or swing > LOOK_CLOSER * WORST_SWINGS and asked_about(hdf)):
                    bad = [off[1 if made > 1 else 3 if spike > 1 else 2][1]]
                if made > 1 and not sooner and swing <= WORST_SWINGS and closest_ft and (where := makes_water(hdf, b.scene, pl, closest_ft)):
                    raise Swings(off[1][1], where, water=True)
                if not bad and (best is None or size <= best[0]):
                    return r
                if not bad:  # good enough, but the run before it was better
                    break
                why = f"it finished with {' and '.join(bad)}"
                if swing > WORST_SWINGS and not sooner:
                    flat, where = rims(r, b.scene) if still else [], sparse(r, b.scene, closest_ft) if closest_ft else None
                    if where and any(lo <= where[1] and where[0] <= hi for lo, hi in flat):
                        where = None  # one cure at a place, the one for its cause first
                    if flat or where:
                        raise Swings(why, where, flat)
                same = max(off[0][0], off[2][0], off[3][0]) <= allowed and abs(last.get(solver, 1e9) - abs(r.volume_error_pct)) < 0.25 * last.get(solver, 0.0)
                last[solver] = abs(r.volume_error_pct)
                if best is None or size < best[0]:
                    best = size, r, list(tries), (tables.now(), dict(own), kept_tables.mark(prj, pl.geometry))
                    shutil.copy2(hdf, hdf.with_suffix(".best"))
                if same:  # a shorter interval does not change the error, so the run is not unstable, and other ways of computing will not help
                    break
            except HecError as e:
                if new := tables.refused():
                    other_tables(new)
                    continue
                bad = _broken_off(hdf, b.scene, ras1d_files.first_flows(b.scene, pl)[2:]) if "unstable" in str(e).lower() else []
                if bad and (new := tables.next(bad)):
                    other_tables(new)
                    continue
                if own := b.scene.falls.get(pl.sid):
                    low = "unstable" in str(e).lower()
                    up = falls.higher(own, never) if tries_up and low else falls.proven(own, never)
                    if not up or up == own:
                        without(str(e))
                        continue
                    tries_up = max(tries_up - 1, 0)
                    falls.give(b.scene, pl, i, up, prj, version)
                    progress.of(say).start(pl.sid, timing.plan_s(b, pl, fresh=True))
                    say(("HEC-RAS breaks off with weirs that stand so low over the ground at the steep falls. " if low else f"HEC-RAS does not get through with these weirs at the steep falls of the ground ({str(e)[:200]}). ")
                        + f"Trying again with {'higher ones' if any(w.over_ft > own[rs].over_ft for rs, w in up.items()) else 'fewer'}")
                    continue
                if len(tries) == 1 and best is None and not same_tables and another_way_may_help(str(e)) and (new := tables.plain()):
                    tries[:] = ways
                    pl.interval = _interval(tries[0][1])
                    other_tables(new)
                    continue
                if (len(tries) == 1 and best is None) or not another_way_may_help(str(e)):
                    if bad:
                        raise HecError(f"{e} {_ends(called(bad[0][0], 0.0)[0], bad[0][1][0])}") from e
                    raise
                why = str(e)[:300]
            tries.pop(0)
            if tries:
                pl.interval = _interval(tries[0][1])
                progress.of(say).start("look" if look else pl.sid, timing.plan_s(b, pl))
                say(f"The {pl.title.lower()} run {'was not stable' if 'unstable' in why.lower() or why.startswith('it finished') else 'did not finish'} ({why}). Trying again with {words(tries[0])}")
        if best is None:
            raise HecError(why)
        if look and best[1].ws_error_ft > LOST_FT:
            raise HecError(f"HEC-RAS stayed unstable in the first look at how high the flood rises. The best of its runs missed the water surface by {best[1].ws_error_ft:.0f} ft")
        _, r, tries[:], then = best
        as_then(*then)
        _write(prog, prj, i, pl, b, *tries[0])
        kept_runs.back(prog, prj, i, hdf.with_suffix(".best"))
        say(f"No other way of computing the {pl.title.lower()} does better than {words(tries[0])}. OpenEAP keeps that run, with a volume error of {abs(r.volume_error_pct):.1f}% and a water "
            f"surface error of {r.ws_error_ft:.2f} ft" + (", and with a flow that jumps up and down in places" if swings(r)[0] > WORST_SWINGS else ""))
        return r
    finally:
        take_away(hdf.with_suffix(".best"))


def on_the_same_tables(prog, prj: Path, i: int, pl, b, tries: list[tuple[str, float]], timeout_s: float, say: Callable[[str], None]) -> Optional[Plan]:
    """A flood once more, because the one that it is compared with, which came after it, needed another table for a road: HEC-RAS can hold the water above a bridge feet higher with one table than with another, and the failure of a dam
    would seem to lower the flood there, or to raise it by too much. The model stays as that flood left it. None: HEC-RAS does not get through this way, and the results from before stay."""
    hdf, version, tables = prj.with_suffix(f".p{i:02d}.hdf"), ras_run.version_text(prog), road_tables.Tries(b.scene, 0)
    first, was, roads, model = hdf.with_suffix(".first"), kept_runs._here(prj, i), tables.now(), kept_tables.mark(prj)
    plan, how = hdf.with_suffix(""), (pl.one, pl.interval)
    text = plan.read_bytes()
    shutil.copy2(hdf, first)
    try:
        if pl.geometry > 1:
            falls.give(b.scene, pl, i, b.scene.falls[pl.sid], prj, version)
        return compute(prog, prj, i, pl, b, list(tries), timeout_s, say, same_tables=True)
    except HecError as e:
        say(f"HEC-RAS does not get through the {pl.title.lower()} that way ({str(e)[:200]}). OpenEAP keeps the results from before")
        pl.one, pl.interval = how
        plan.write_bytes(text)
        kept_runs.again(prj, i, first, was)
        return None
    finally:
        take_away(first)
        if kept_tables.mark(prj) != model:  # as with ground beside a road that this smaller flood does not reach
            tables.back(roads)
            _written_again(prj, b.scene, version)
            kept_tables.take(prj)


def _written_again(prj: Path, sc, version: str, look: bool = False) -> None:
    """The geometry file with other tables for the roads. The floods that are there stay the ones of this model."""
    was = prj.with_suffix(".g01").stat().st_mtime
    ras_files.put(prj.with_suffix(".g01"), ras1d_files.geometry(sc, version, look))
    kept_runs.still(prj, was)


def _write(prog, prj: Path, i: int, pl, b, solver: str, step: float) -> None:
    """The plan file for one way of computing it."""
    from .ras_model import _interval

    pl.one, pl.interval = replace(pl.one, solver=solver), _interval(step)
    ras_files.write_plan(b.scene, pl, i, prj, ras_run.version_text(prog))


__all__ = ["CLOSER", "FEW", "Depth1D", "Places1D", "Swings", "after_look", "another_way_may_help", "attempts", "compute", "over_the_ends", "read", "settle", "skip_start", "unsettled", "FURTHER"]
