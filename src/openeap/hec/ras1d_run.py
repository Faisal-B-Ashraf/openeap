"""Run the 1D HEC-RAS model (ras1d.py) and read its results the way the 2D ones are read (ras_read.py): cross sections stand in for cells, and
between two sections the water surface slopes evenly from one to the other."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon

from .. import progress
from . import ras1d_files, ras_files, ras_read, ras_run, road_tables, timing
from .hms_model import HecError
from .ras1d import Scene1D, between, side_valleys
from .ras_read import BASE, HYDRO, LEVELS, SERIES, Mesh, Plan, _attr, _num, hydrograph, volume_error

FURTHER = (1.0, 1.8, 3.0)  # how much further than the list says a section may go for high ground, one look after the other
WORST_WS_FT, WORST_VOLUME_PCT = 0.5, 2.0  # past these errors a finished run counts as unstable
WORST_SWINGS = 2.0  # and so it does when the flow at a section jumps up and down by more than this many times its flood in all: about ten times by a fifth of it
SWING_MIN = 20.0  # a flood rises and falls more slowly than this
SWING_BAND = 0.1  # ups and downs smaller than this part of the flood at a section do not count: they move the water by inches
START_HR = 0.25  # in this time HEC-RAS's first guess of the water in the river gives way to the storm's flow
UNSETTLED, SETTLES_LONGER = 0.2, 4.0  # a flow this far off at the start, against the largest there later, asks for so many times the hours to settle


def _text(v) -> str:
    return (v.decode(errors="replace") if isinstance(v, bytes) else str(v)).strip()


def read(hdf: Path, sid: str, sc: Scene1D, trigger: Optional[float] = None) -> Plan:
    """One finished plan. trigger: the pool level that starts the breach, for a file that does not say when it did."""
    import h5py

    try:
        with h5py.File(hdf, "r") as f:
            at = f["Geometry/Cross Sections/Attributes"][()]
            rs = [_text(x["RS"]) for x in at]
            order = [rs.index(x.rs) for x in sc.valley]
            t = f[f"{SERIES}/Time"][()].astype(float) * 24.0
            xs = f[f"{SERIES}/Cross Sections"]
            wse, q = xs["Water Surface"][()].astype(float), xs["Flow"][()].astype(float)
            pool = f[f"{SERIES}/{LEVELS}"][()][:, 0].astype(float)
            below = rs.index(sc.sections[1].rs)
            fine = f.get(f"{HYDRO}/Cross Sections/Cross Section Attributes")
            named = [_text(x[2]) for x in fine[()]] if fine is not None else []
            dam = next((k for k in f.get(f"{HYDRO}/Inline Structures") or {} if k.split()[-1] == sc.dam_rs), "")
            often = (hydrograph(f, f"Inline Structures/{dam}/Structure Variables", 0) if dam else None) or \
                (hydrograph(f, "Cross Sections/Flow", named.index(rs[below])) if rs[below] in named else None) or (t, q[:, below], pool)
            br, width = None, None
            lines = f.get(f"{SERIES}/Inline Structures")
            for k in lines or {}:
                g = lines[k]
                if hasattr(g, "keys") and "Breaching Variables" in g:
                    b = g["Breaching Variables"]
                    width = np.nan_to_num(b[()][:, 2].astype(float))
                    br = _num(_attr(b, "Breach at Time (Days)")) * 24.0
            s = f["Results/Unsteady/Summary"]
            _, err, says = volume_error(f)
            took, ws_err = _attr(s, "Computation Time Total", ""), _num(_attr(s, "Maximum WSEL Error"))
            top = f.get(f"{BASE}/Summary Output/Cross Sections/Maximum Water Surface")
            top = top[()].astype(float) if top is not None and top.shape == (2, len(rs)) else None
    except (KeyError, ValueError) as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} does not hold what is expected: {e}") from None
    except OSError as e:
        raise HecError(f"The HEC-RAS result file {hdf.name} cannot be read ({e}).") from None
    if trigger is not None and (br is None or not np.isfinite(br)):
        up = np.flatnonzero(pool >= trigger - 0.005)
        br = float(t[up[0]]) if len(up) else None
    wse, q = wse[:, order], q[:, order]
    n = len(order)
    pairs = np.column_stack((np.arange(n - 1), np.arange(1, n)))
    mesh = Mesh(sc.cells, np.array([x.low for x in sc.valley]), pairs, np.ones(n - 1), np.ones(n, bool))
    wse = np.fmax(wse, mesh.low)
    if top is not None:
        high, when = np.fmax(top[0][order], wse.max(axis=0)), top[1][order] * 24.0
        when = np.where((when >= 0) & (when <= t[-1] + 1e-6), when, t[wse.argmax(axis=0)])
    else:
        high, when = wse.max(axis=0), t[wse.argmax(axis=0)]
    return Plan(sid, mesh, t, wse, high, when, q, often[1], often[2], br, width, q[:, -1], err, ws_err, str(took or ""), dam_hr=often[0], hec_volume_pct=says)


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


class Depth1D:
    """The highest water of one plan over the terrain grid. Low ground that the water does not reach from the river stays dry."""

    def __init__(self, pl: Plan, ground, sc: Scene1D):
        from rasterio import features
        from rasterio.transform import from_origin

        self.pl, self.ground, self.sc = pl, ground, sc
        v = sc.valley
        self.a = np.array([x.line[0] for x in v])
        d = np.array([x.line[-1] - x.line[0] for x in v])
        self.u = d / np.hypot(*d.T)[:, None]
        quads = [between(p, q) for p, q in zip(v[:-1], v[1:])]
        self.area = shapely.unary_union([q.buffer(0.5) for q in quads])
        s = self.step = ras_read.pixel_ft(self.area, ground)
        x0, y0, x1, y1 = self.area.bounds
        self.x0, self.y1 = x0 - 2 * s, y1 + 2 * s
        shp = int(np.ceil((self.y1 - y0) / s)) + 2, int(np.ceil((x1 - self.x0) / s)) + 2
        # the number of the stretch between two sections at every pixel, 0 outside; the upstream one where two overlap on the inside of a bend
        self.which = features.rasterize([(q, i + 1) for i, q in reversed(list(enumerate(quads)))], out_shape=shp, transform=from_origin(self.x0, self.y1, s, s), dtype="int32")
        self.stream = LineString(sc.river_line[2:])
        self._limit = None
        # Beyond the ends of the sections the water of a side valley stands as high as the river beside it. The model has that water as storage only,
        # so its ground is added to the map here.
        self.sides = side_valleys(v, pl.top, ground, self.area, sc.past, sc.dam_line, foot=True)
        self.area = self.area.union(self.sides.ground)

    def _between(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(number of the section above each point, -1 outside; how far the point is from it to the next one, 0 to 1)."""
        c = np.floor((p[:, 0] - self.x0) / self.step).astype(int)
        r = np.floor((self.y1 - p[:, 1]) / self.step).astype(int)
        ok = (r >= 0) & (r < self.which.shape[0]) & (c >= 0) & (c < self.which.shape[1])
        i = np.zeros(len(p), int)
        i[ok] = self.which[r[ok], c[ok]]
        i -= 1
        k = np.maximum(i, 0)
        off = lambda j: np.abs((p[:, 0] - self.a[j, 0]) * self.u[j, 1] - (p[:, 1] - self.a[j, 1]) * self.u[j, 0])  # noqa: E731
        up, dn = off(k), off(np.minimum(k + 1, len(self.a) - 1))
        return i, up / np.maximum(up + dn, 1e-9)

    def cell(self, xy) -> np.ndarray:
        """The nearest cross section to each point, -1 outside the model."""
        p = np.asarray(xy, float).reshape(-1, 2)
        i, f = self._between(p)
        out = np.where(i < 0, -1, i + (f > 0.5))
        up = (i < 0) & shapely.contains_xy(self.sides.ground, p[:, 0], p[:, 1])
        if up.any():
            out[up] = self.sides.cell[self.sides.nearest(p[up])]
        return out

    def surface(self, p: np.ndarray) -> np.ndarray:
        i, f = self._between(p)
        k = np.maximum(i, 0)
        z = self.pl.top[k] * (1 - f) + self.pl.top[np.minimum(k + 1, len(self.a) - 1)] * f
        z = np.where(i < 0, np.nan, z)
        up = (i < 0) & shapely.contains_xy(self.sides.ground, p[:, 0], p[:, 1])
        if up.any():
            z[up] = self.sides.level[self.sides.nearest(p[up])]
        return z

    def at(self, xy) -> np.ndarray:
        p = np.asarray(xy, float).reshape(-1, 2)
        d = self.surface(p) - self.ground.at(p)
        wet = shapely.contains_xy(self.limit().buffer(self.step), p[:, 0], p[:, 1])
        return np.where(self.cell(p) < 0, np.nan, np.where(wet, np.nan_to_num(np.fmax(d, 0.0)), 0.0))

    def limit(self, least: float = ras_read.WET_FT):
        if self._limit is None:
            wet = ras_read.draw_limit(self.area, self.ground, lambda p: self.surface(p) - self.ground.at(p), least, 50.0)
            near = self.stream.buffer(max(4 * self.step, 30.0))
            keep = [g for g in shapely.get_parts(wet) if g.intersects(near)]
            self._limit = shapely.unary_union(keep) if keep else MultiPolygon()
        return self._limit


class Places1D:
    def __init__(self, pl: Plan, built, river: np.ndarray, toe: float):
        self.pl = pl
        self.s = np.array([x.s for x in built.scene.valley])
        self.depth = Depth1D(pl, built.ground, built.scene)

    def first(self) -> int:
        return 0

    def near(self, s: float) -> int:
        return int(np.argmin(np.abs(self.s - s)))

    def flow(self, s: float) -> np.ndarray:
        """The flow at a distance below the dam. A flood never carries more at one section than at both of its neighbors, so a short jump of the solution there is cut off."""
        i, q = self.near(s), self.pl.face_flow
        return np.minimum(q[:, i], np.nanmax(q[:, [i - 1, i + 1]])).astype(float) if 0 < i < q.shape[1] - 1 else q[:, i].astype(float)

    def ends(self):
        """The dam and the ground past the lower end of the model: the flood's outline is cut there on purpose."""
        w = max(4 * self.depth.step, 60.0)
        return shapely.unary_union([self.depth.sides.closed.buffer(w), LineString(self.depth.sc.valley[-1].line[[0, -1]]).buffer(w)])

    def beside(self, s: float) -> tuple[int, int]:
        i = self.near(s)
        return max(i - 1, 0), min(i + 1, len(self.s) - 1)


def over_the_ends(pl: Plan, sc: Scene1D) -> list[int]:
    """The cross sections whose end the water rises above."""
    return [i for i, x in enumerate(sc.valley) if pl.top[i] > min(x.z[0], x.z[-1]) + 0.05]


def swings(pl: Plan) -> tuple[float, int]:
    """(how much the flow jumps up and down, as a part of its peak; the number of the section) where it does so most. A flood with two peaks has more than one rise and one fall too, and a
    sharp one is over in minutes. So only what goes beyond one rise and one fall and is gone in an average over 20 minutes counts, and nothing smaller than a tenth of the flood there."""
    from scipy.ndimage import uniform_filter1d

    q = pl.face_flow
    if q is None or len(q) < 5:
        return 0.0, 0
    high, low = q.max(axis=0), q.min(axis=0)
    q = _without_small(q, SWING_BAND * np.maximum(high - low, 0.25 * high))
    ups, high, low = np.abs(np.diff(q, axis=0)).sum(axis=0), q.max(axis=0), q.min(axis=0)
    calm = np.abs(np.diff(uniform_filter1d(q, max(int(round(SWING_MIN / 60.0 / (pl.t_hr[1] - pl.t_hr[0]))), 1), axis=0, mode="nearest"), axis=0)).sum(axis=0)
    more = np.minimum(ups - 2 * high + q[0] + q[-1], ups - calm) / np.maximum(high - low, 0.25 * np.maximum(high, 1.0))
    more = np.where(high >= 0.1 * high.max(), more, 0.0)
    return float(more.max()), int(more.argmax())


def _without_small(q: np.ndarray, band: np.ndarray) -> np.ndarray:
    """The flow at every section without its ups and downs that are smaller than `band`."""
    out, y = np.empty_like(q), q[0]
    for k, x in enumerate(q):
        y = out[k] = np.clip(y, x - band / 2, x + band / 2)
    return out


def another_way_may_help(why: str) -> bool:
    """Whether another solver or step can do what this one could not. None can where HEC-RAS refuses the data or does not start."""
    why = why.lower()
    return "refused the data" not in why and any(x in why for x in ("unstable", "failed to run", "did not finish the plan in", "stood still"))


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


def compute(prog, prj: Path, i: int, pl, b, tries: list[tuple[str, float]], timeout_s: float, say: Callable[[str], None], look: bool = False, longer: bool = False) -> Plan:
    """One plan with the first way of computing it that works; `tries` is left starting there, for the plans after it. When none works cleanly, the finished
    run with the smallest errors is kept, and the checks tell the user about them. look: only for a first look at the water levels, so errors up to five
    times larger will do. longer: give the river more time to settle where it needs it."""
    from .ras_model import _interval

    hdf = prj.with_suffix(f".p{i:02d}.hdf")
    best: Optional[tuple[float, Plan, list]] = None  # how large its errors are against what is allowed, the run, the tries from there on
    last: dict[str, float] = {}  # the volume error of the last run by solver
    allowed = 5.0 if look else 1.0
    again = 0 if look else road_tables.TRIES
    why = ""
    try:
        while tries:
            solver, every = tries[0]
            _write(prog, prj, i, pl, b, solver, every)
            try:
                r = read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid, b.scene, pl.breach.trigger_elev if pl.breach else None)
                first = ras1d_files.first_flows(b.scene, pl)[2:]
                far = unsettled(r, first) if longer and pl.one.warmup_hr else None
                if far is not None:
                    longer, was = False, pl.one.warmup_hr
                    pl.one = replace(pl.one, warmup_hr=SETTLES_LONGER * was)
                    progress.of(say).start(pl.sid, timing.plan_s(b, pl))
                    say(f"{b.scene.valley[far].s / 5280:.1f} miles below the dam the river had not settled after {was:g} hours: it carries {r.face_flow[0, far]:,.0f} cfs instead of {first[far]:,.0f} "
                        f"when the run starts. Running it again with {pl.one.warmup_hr:g} hours to settle")
                    continue
                bad = [] if look else road_tables.wrong(hdf, b.scene, r.face_flow)
                r.wrong_tables = [(k.way.road.name, step.level - k.off, step) for k, step in bad]
                if bad and again:
                    again, (k, step) = again - 1, max(bad, key=lambda x: x[1].over_ft)
                    for one, _ in bad:
                        road_tables.resize(b.scene, one, road_tables.MORE * one.most)
                    ras_files.put(prj.with_suffix(".g01"), ras1d_files.geometry(b.scene, ras_run.version_text(prog)))
                    progress.of(say).start(pl.sid, timing.plan_s(b, pl))
                    say(f"HEC-RAS's table for {k.way.road.name} holds the water above it at {step.level - k.off:.1f} ft from {step.lo:,.0f} to {step.hi:,.0f} cfs, about {step.over_ft:.1f} ft too high. "
                        "Running it again with other points in that table")
                    continue
                if pl.sid == "sunny_day":
                    settle(r, first)
                elif not pl.one.warmup_hr:
                    skip_start(r)
                swing, at = swings(r)
                off = [(r.ws_error_ft / WORST_WS_FT, f"a water surface error of {r.ws_error_ft:.2f} ft"), (abs(r.volume_error_pct) / WORST_VOLUME_PCT, f"a volume error of {abs(r.volume_error_pct):.2f} %"),
                       (swing / WORST_SWINGS, f"a flow that jumps up and down {b.scene.valley[at].s / 5280:.1f} miles below the dam")]
                bad = [x for k, x in off if k > allowed]
                if not bad:
                    return r
                why, size = f"it finished with {' and '.join(bad)}", max(k for k, _ in off)
                same = max(off[0][0], off[2][0]) <= allowed and abs(last.get(solver, 1e9) - abs(r.volume_error_pct)) < 0.25 * last.get(solver, 0.0)
                last[solver] = abs(r.volume_error_pct)
                if best is None or size < best[0]:
                    best = size, r, list(tries)
                    shutil.copy2(hdf, hdf.with_suffix(".best"))
                if same:  # a shorter interval does not change the error, so the run is not unstable, and other ways of computing will not help
                    break
            except HecError as e:
                if (len(tries) == 1 and best is None) or not another_way_may_help(str(e)):
                    raise
                why = str(e)[:300]
            tries.pop(0)
            if tries:
                pl.interval = _interval(tries[0][1])
                progress.of(say).start("look" if look else pl.sid, timing.plan_s(b, pl))
                say(f"The {pl.title.lower()} run {'was not stable' if 'unstable' in why.lower() or why.startswith('it finished') else 'did not finish'} ({why}). Trying again with {words(tries[0])}")
        if best is None:
            raise HecError(why)
        _, r, tries[:] = best
        _write(prog, prj, i, pl, b, *tries[0])
        shutil.copy2(hdf.with_suffix(".best"), hdf)
        say(f"No other way of computing the {pl.title.lower()} does better than {words(tries[0])}. OpenEAP keeps that run, with a volume error of {abs(r.volume_error_pct):.1f}% and a water "
            f"surface error of {r.ws_error_ft:.2f} ft" + (", and with a flow that jumps up and down in places" if swings(r)[0] > WORST_SWINGS else ""))
        return r
    finally:
        hdf.with_suffix(".best").unlink(missing_ok=True)


def _write(prog, prj: Path, i: int, pl, b, solver: str, step: float) -> None:
    """The plan file for one way of computing it."""
    from .ras_model import _interval

    pl.one, pl.interval = replace(pl.one, solver=solver), _interval(step)
    ras_files.write_plan(b.scene, pl, i, prj, ras_run.version_text(prog))


__all__ = ["Depth1D", "Places1D", "after_look", "another_way_may_help", "attempts", "compute", "over_the_ends", "read", "settle", "skip_start", "unsettled", "FURTHER"]
