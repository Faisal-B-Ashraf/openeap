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
from . import ras1d_files, ras_files, ras_read, ras_run, timing
from .hms_model import HecError
from .ras1d import Scene1D, between, side_valleys
from .ras_read import BASE, SERIES, Mesh, Plan, _attr, _num

FURTHER = (1.0, 1.8, 3.0)  # how much further than the list says a section may go for high ground, one look after the other
WORST_WS_FT, WORST_VOLUME_PCT = 0.5, 2.0  # past these errors a finished run counts as unstable
START_HR = 0.25  # in this time HEC-RAS's first guess of the water in the river gives way to the storm's flow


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
            pool = f[f"{SERIES}/Storage Areas/Water Surface"][()][:, 0].astype(float)
            dam = q[:, rs.index(sc.sections[1].rs)]
            br, width = None, None
            lines = f.get(f"{SERIES}/Inline Structures")
            for k in lines or {}:
                g = lines[k]
                if hasattr(g, "keys") and "Breaching Variables" in g:
                    b = g["Breaching Variables"]
                    width = np.nan_to_num(b[()][:, 2].astype(float))
                    br = _num(_attr(b, "Breach at Time (Days)")) * 24.0
            s = f["Results/Unsteady/Summary"]
            vol = s.get("Volume Accounting")
            err = _num(_attr(vol, "Error Percent")) if vol is not None else float("nan")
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
    return Plan(sid, mesh, t, wse, high, when, q, dam, pool, br, width, q[:, -1], err, ws_err, str(took or ""))


def settle(pl: Plan, first: list[float]) -> None:
    """Take out the start of a sunny-day run, where water that HEC-RAS had put into the river too high or held back drains away. While the flow at a
    section falls from the start, down to its first flow or until it rises again (the flood is there), the section keeps the water level and the
    flow of the end of that fall."""
    for i, q in enumerate(first):
        f = pl.face_flow[:, i]
        up = f > np.minimum.accumulate(f) + 0.02 * f[0]
        k = int(f[:int(up.argmax()) if up.any() else len(f)].argmin())
        there = f[:k + 1] <= 1.15 * q + 1.0
        k = int(there.argmax()) if there.any() else k
        _from(pl, i, k)


def skip_start(pl: Plan) -> None:
    """Take the first quarter of an hour out of a storm: the water of HEC-RAS's first guess that runs off then is not the flood."""
    k = int(np.searchsorted(pl.t_hr, pl.t_hr[0] + START_HR))
    for i in range(pl.wse.shape[1] if 0 < k < len(pl.t_hr) else 0):
        _from(pl, i, k)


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
        self.sides = side_valleys(v, pl.top, ground, self.area)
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
        return self.pl.face_flow[:, self.near(s)].astype(float)

    def beside(self, s: float) -> tuple[int, int]:
        i = self.near(s)
        return max(i - 1, 0), min(i + 1, len(self.s) - 1)


def over_the_ends(pl: Plan, sc: Scene1D) -> list[int]:
    """The cross sections whose end the water rises above."""
    return [i for i, x in enumerate(sc.valley) if pl.top[i] > min(x.z[0], x.z[-1]) + 0.05]


def words(how: tuple[str, float]) -> str:
    return f"{'finite volume' if how[0] == 'fv' else 'finite difference'} at {how[1]:g} s"


def attempts(v: dict, sheet) -> list[tuple[str, float]]:
    """(solver, interval) to try one after the other; a value the user set stays."""
    from .ras_settings import SECONDS

    mine, step = str(v["solver"]), float(v["step_s"])
    steps = [step] if sheet.var("step_s").changed else [step, max([x for x in SECONDS if x <= step / 3] or [SECONDS[0]])]
    solvers = [mine] if sheet.var("solver").changed else [mine, "fv" if mine == "fd" else "fd"]
    return list(dict.fromkeys((m, x) for m in solvers for x in steps))


def compute(prog, prj: Path, i: int, pl, b, tries: list[tuple[str, float]], timeout_s: float, say: Callable[[str], None], look: bool = False) -> Plan:
    """One plan with the first way of computing it that works; `tries` is left starting there, for the plans after it. When none works cleanly, the finished
    run with the smallest errors is kept, and the checks tell the user about them. look: only for a first look at the water levels, so errors up to five
    times larger will do."""
    from .ras_model import _interval

    hdf = prj.with_suffix(f".p{i:02d}.hdf")
    best: Optional[tuple[float, Plan, list]] = None  # how large its errors are against what is allowed, the run, the tries from there on
    last: dict[str, float] = {}  # the volume error of the last run by solver
    allowed = 5.0 if look else 1.0
    why = ""
    try:
        while tries:
            solver, step = tries[0]
            _write(prog, prj, i, pl, b, solver, step)
            try:
                r = read(ras_run.compute(prog, prj, i, timeout_s, say), pl.sid, b.scene, pl.breach.trigger_elev if pl.breach else None)
                if pl.sid == "sunny_day":
                    settle(r, ras1d_files.first_flows(b.scene, pl)[2:])
                else:
                    skip_start(r)
                off = [(x / most, f"{what} of {x:.2f} {unit}") for what, x, most, unit in (("a water surface error", r.ws_error_ft, WORST_WS_FT, "ft"),
                                                                                             ("a volume error", abs(r.volume_error_pct), WORST_VOLUME_PCT, "%"))]
                bad = [x for k, x in off if k > allowed]
                if not bad:
                    return r
                why, size = f"it finished with {' and '.join(bad)}", max(k for k, _ in off)
                same = r.ws_error_ft <= WORST_WS_FT * allowed and abs(last.get(solver, 1e9) - abs(r.volume_error_pct)) < 0.25 * last.get(solver, 0.0)
                last[solver] = abs(r.volume_error_pct)
                if best is None or size < best[0]:
                    best = size, r, list(tries)
                    shutil.copy2(hdf, hdf.with_suffix(".best"))
                if same:  # a shorter interval does not change the error, so the run is not unstable, and other ways of computing will not help
                    break
            except HecError as e:
                if len(tries) == 1 and best is None:
                    raise
                why = str(e)[:300]
            tries.pop(0)
            if tries:
                pl.interval = _interval(tries[0][1])
                progress.of(say).start("look" if look else pl.sid, timing.plan_s(b, pl))
                say(f"The {pl.title.lower()} run was not stable ({why}). Trying again with {words(tries[0])}")
        if best is None:
            raise HecError(why)
        _, r, tries[:] = best
        _write(prog, prj, i, pl, b, *tries[0])
        shutil.copy2(hdf.with_suffix(".best"), hdf)
        say(f"No other way of computing the {pl.title.lower()} does better than {words(tries[0])}. OpenEAP keeps that run, with a volume error of {abs(r.volume_error_pct):.1f}% and a water "
            f"surface error of {r.ws_error_ft:.2f} ft")
        return r
    finally:
        hdf.with_suffix(".best").unlink(missing_ok=True)


def _write(prog, prj: Path, i: int, pl, b, solver: str, step: float) -> None:
    """The plan file for one way of computing it."""
    from .ras_model import _interval

    pl.one, pl.interval = replace(pl.one, solver=solver), _interval(step)
    ras_files.write_plan(b.scene, pl, i, prj, ras_run.version_text(prog))


__all__ = ["Depth1D", "Places1D", "attempts", "compute", "over_the_ends", "read", "settle", "skip_start", "FURTHER"]
