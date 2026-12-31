"""A stand-in for Ras.exe: result files in the layout HEC-RAS 6.2 writes, with a made-up flood wave running down the valley."""

import re
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from openeap.hec import ras1d_files
from openeap.hec.ras_files import AREA, DAM, OUTLET, POOL
from openeap.research import downstream as DS

PEAK = {"sdf_no_breach": 6000.0, "sdf": 30000.0, "sunny_day": 15000.0}
MPH = 4.0  # how fast the wave runs down the valley
DEEP = {"sdf_no_breach": 6.0, "sdf": 14.0, "sunny_day": 9.0}


def tables(geometry: Path) -> str:
    """Face tables with the n values of the land cover layer the geometry points to, else one value."""
    import h5py

    with h5py.File(geometry, "r+") as f:
        a = f["Geometry"].attrs
        n = [0.08]
        if "Land Cover Filename" in a:
            with h5py.File(geometry.parent / a["Land Cover Filename"].decode().replace("\\", "/")) as h:
                if h["Raster Map"]["ID"][()].max() <= 255:  # with a higher number of a class HEC-RAS 6.6 leaves the tables as they are, without a word
                    n = list(h["Variables"]["ManningsN"])
        k = f"Geometry/2D Flow Areas/{AREA}/Faces Area Elevation Values"
        if k in f:
            del f[k]
        f[k] = np.array([[300.0, 0.0, 0.0, v] for v in n], "float32")
    return ""


def road_curve(k) -> tuple[np.ndarray, np.ndarray]:
    """The water above a road for flows up to the largest one its table was made for, nothing below it holding it back."""
    q = np.geomspace(100.0, k.most, 24)
    return q, float(k.top_up[1].min()) + (q / (2.6 * 300.0)) ** (2 / 3)


def given(geometry: Path, rs: str) -> Optional[np.ndarray]:
    """(flow, level) with nothing below the road that holds the water back, where the geometry file gives its table: HEC-RAS takes that and works none out."""
    block = next((x for x in re.split(r"^(?=Type RM Length)", geometry.read_text(), flags=re.M) if x.split("\n")[0].split(",")[1:2] == [rs.ljust(8)] and "BC Use User HTab Curves=-1" in x), None)
    if block is None:
        return None
    n, rows = re.search(r"^BC User HTab FreeFlow\(D\)= (\d+) \n((?:[ \d.]+\n)+)", block, re.M).groups()
    text = "".join(rows.splitlines())
    return np.array([float(text[i:i + 16]) for i in range(0, len(text), 16)]).reshape(int(n), 2)


def reservoir(built, pl, t: np.ndarray, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """(flow at the dam, pool) that belong together: up to `t0` the storm lifts the pool by 2 ft where it brings that much, and then the breach lets out no more than there is."""
    e, v = np.array(built.scene.elev_volume, float).T
    added = lambda q: np.r_[0.0, np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(t))] * 3600 / 43560  # noqa: E731  (acre-ft)
    dt, into = pl.pool_inflow
    came, start = np.interp(t, np.arange(len(into)) * dt / 60, into), pl.pool_start_elev
    have, wanted = np.interp([start, start + 2.0], e, v)
    q = came * (1 - min((wanted - have) / max(np.interp(t0, t, added(came)), 1e-9), 1.0) * (pl.sid != "sunny_day") * (t <= t0))
    if pl.breach:
        top = t[np.argmin(abs(t - t0 - 0.25))]
        wide = min(0.4, 0.8 * (have - v[0]) * 43560 / 3600 / (PEAK[pl.sid] * np.sqrt(np.pi)))
        q = np.maximum(q, PEAK[pl.sid] * np.exp(-(((t - top) / wide) ** 2)) * (t > t0))
    return q, np.interp(have + added(came - q), v, e)


def write_1d(hdf: Path, built, pl) -> Path:
    """The same made-up wave through the cross sections of a 1D model."""
    import h5py

    sc = built.scene
    t = np.arange(0, pl.hours + 1e-9, int(pl.mapping_interval.rstrip("MIN")) / 60)
    s = np.array([x.s for x in sc.sections])
    low = np.array([x.low for x in sc.sections])
    t0 = 0.5 if pl.sid == "sunny_day" else 0.6 * pl.hours
    r = np.maximum(s, 0.0)
    slow = np.exp(-(((t[:, None] - t0) / 3) ** 2))
    wave = np.exp(-(((t[:, None] - t0 - 0.25 - r / 5280 / MPH) / 0.4) ** 2)) * np.exp(-r / 40000)
    h = DEEP[pl.sid] * (slow * np.ones((1, len(s))) if pl.sid == "sdf_no_breach" else wave)
    if pl.sid == "sdf":
        h = np.maximum(h, DEEP["sdf_no_breach"] * slow)
    q_dam, pool = reservoir(built, pl, t, t0)
    wse = low + np.maximum(h, 0.5)
    wse[:, :2] = pool[:, None]
    rise = np.clip((slow - slow[0]) / (1 - slow[0]), 0, None)  # from the first flow up, as after the time to settle
    q = PEAK[pl.sid] * (rise * np.ones((1, len(s))) if pl.sid == "sdf_no_breach" else np.exp(-(((t[:, None] - t0 - 0.25 - r / 5280 / MPH) / 0.4) ** 2)) * np.exp(-r / 60000))
    q = np.maximum(q, ras1d_files.first_flows(sc, pl))
    q[:, :2] = q_dam[:, None]
    hdf.unlink(missing_ok=True)
    with h5py.File(hdf, "w") as f:
        at = np.array([(b"River", b"Below dam", x.rs.encode()) for x in sc.sections], dtype=[("River", "S16"), ("Reach", "S16"), ("RS", "S8")])
        f["Geometry/Cross Sections/Attributes"] = at
        for k in sc.nodes:
            v = np.column_stack(road_curve(k)) if (own := given(hdf.with_name(f"{hdf.name.split('.')[0]}.g{pl.geometry:02d}"), k.rs)) is None else own
            f[f"Geometry/Structures/Property Tables/River, Below dam ({k.rs})/Info"] = np.array([[0, len(v)]])
            f[f"Geometry/Structures/Property Tables/River, Below dam ({k.rs})/Values"] = v
        ser = f.create_group("Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series")
        ser["Time"] = t / 24
        ser["Cross Sections/Water Surface"], ser["Cross Sections/Flow"] = wse.astype("float32"), q.astype("float32")
        ser["Storage Areas/Water Surface"] = pool[:, None]
        su = f.create_group("Results/Unsteady/Summary")
        su.attrs["Solution"], su.attrs["Maximum WSEL Error"], su.attrs["Computation Time Total"] = b"Unsteady Finished Successfully", 0.001, b"00:00:05"
        su.create_group("Volume Accounting").attrs["Error Percent"] = 0.05
    return hdf


def other_dam(k, breach, t: np.ndarray, wave: np.ndarray, q_dam: np.ndarray) -> tuple[np.ndarray, float]:
    """(flow, the two water levels at another dam and the flow over its top, the hour at which its breach begins or nan). The flood brings its pond up from 2 ft under its top to 1.5 ft over it."""
    top = k.way.road.level + k.off
    above = top - 2.0 + 3.5 * wave / max(wave.max(), 1e-9)
    there = np.flatnonzero(above >= breach.trigger_elev) if breach is not None else []
    return np.column_stack([q_dam.max() * (0.05 + wave), above, np.full(len(t), top - 20.0), np.zeros(len(t))]), t[there[0]] if len(there) else np.nan


def write(hdf: Path, built, pl, geometry: Path = None) -> Path:
    import h5py

    if pl.one is not None:
        return write_1d(hdf, built, pl)

    if geometry is not None:
        with h5py.File(geometry, "w") as f:
            f.create_group("Geometry")
        tables(geometry)

    sc, gr = built.scene, built.ground
    c, cell = sc.cells, sc.cell_ft
    river = built.river
    key = {tuple(np.floor(p / cell).astype(int)): i for i, p in enumerate(c)}
    ghosts, faces, normal = [], [], []
    for (i, j), k in key.items():
        for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            n = key.get((i + di, j + dj))
            if n is None:
                n = len(c) + len(ghosts)
                ghosts.append(c[k] + np.array([di, dj]) * cell / 2)
            elif di + dj < 0:
                continue
            faces.append((k, n))
            normal.append((di, dj, cell))
    allc = np.vstack([c, ghosts])
    low = np.concatenate([np.minimum.reduce([gr.at(c + np.array(o) * cell / 3) for o in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]), np.full(len(ghosts), np.nan)])
    faces, normal = np.array(faces), np.array(normal, float)
    dt = int(pl.mapping_interval.rstrip("MIN")) / 60
    t = np.arange(0, pl.hours + 1e-9, dt)
    s = DS.project(allc, river, DS._stations(river))[0]
    rs = DS._stations(river)
    bed = np.interp(s, rs, [np.nanmin(gr.at(p + np.array([[dx, dy] for dx in (-200, -100, 0, 100, 200) for dy in (-200, 0, 200)]))) for p in river])
    t0 = 0.5 if pl.sid == "sunny_day" else 0.6 * pl.hours
    wave = lambda x, r: np.exp(-(((x[:, None] - t0 - 0.25 - r[None, :] / 5280 / MPH) / 0.4) ** 2)) * np.exp(-r[None, :] / 40000)  # noqa: E731
    base = DEEP["sdf_no_breach"] * np.exp(-(((t[:, None] - t0) / 3) ** 2)) if pl.sid == "sdf" else 0.0
    h = np.maximum(DEEP[pl.sid] * wave(t, s) if pl.sid != "sdf_no_breach" else DEEP[pl.sid] * np.exp(-(((t[:, None] - t0) / 3) ** 2)) * np.ones((1, len(s))), base)
    wse = np.maximum(bed + h, np.where(np.isnan(low), -np.inf, low))
    wse[:, np.isnan(low)] = np.nan
    q_dam, pool = reservoir(built, pl, t, t0)
    q = np.zeros((len(t), len(faces)), "float32")
    row = np.maximum(np.floor(s / cell).astype(int), 0)
    a, b = faces.T
    at, down = np.minimum(row[a], row[b]), np.sign(row[b] - row[a])
    wet = np.nan_to_num(wse.max(axis=0) - low) > 0.1
    both, up = wet[a] & wet[b], np.where(row[a] < row[b], a, b)
    part = connected_components(coo_matrix((np.ones(both.sum()), (a[both], b[both])), shape=(len(allc), len(allc))), directed=False)[1]
    flood = wet & (part == part[np.where(wet, np.hypot(*(allc - river[0]).T), np.inf).argmin()])  # hangs together with the water at the foot of the dam
    suits = np.select([down == 0, flood[a] & flood[b], flood[up], both], [0, 4, 3, 2], 1)
    best = np.zeros(at.max() + 1, int)
    np.maximum.at(best, at, suits)
    down = down * (suits == best[at])  # the same through each face at one distance from the dam: inside the flood, else out of it over a dry road, else between wet cells, else through every face
    att = np.exp(-s[a] / 60000)
    q[:] = q_dam[:, None] * (down * att / np.maximum(np.bincount(at, np.abs(down))[at], 1))[None, :]
    hdf.unlink(missing_ok=True)
    with h5py.File(hdf, "w") as f:
        g = f.create_group(f"Geometry/2D Flow Areas/{AREA}")
        g["Cells Center Coordinate"], g["Cells Minimum Elevation"] = allc, low.astype("float32")
        g["Faces Cell Indexes"], g["Faces NormalUnitVector and Length"] = faces.astype("int32"), normal.astype("float32")
        fp = np.full((len(allc), 4), -1, "int32")
        fp[: len(c)] = 1
        fp[len(c):, :2] = 1
        g["Cells FacePoint Indexes"] = fp
        ser = f.create_group("Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series")
        ser["Time"] = t / 24
        ar = ser.create_group(f"2D Flow Areas/{AREA}")
        ar["Water Surface"], ar["Face Flow"] = wse.astype("float32"), q
        ar[f"Boundary Conditions/{OUTLET}"] = np.column_stack([wse[:, 0], q_dam])
        top = f.create_group(f"Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas/{AREA}")
        filled = np.where(np.isnan(wse), -9999, wse)
        top["Maximum Water Surface"] = np.vstack([np.where(np.isnan(low), np.nan, filled.max(axis=0)), t[filled.argmax(axis=0)] / 24]).astype("float32")
        con = ser.create_group(f"SA 2D Area Conn/{DAM}")
        con["Structure Variables"] = np.column_stack([q_dam, q_dam, np.full(len(t), pl.pool_start_elev), np.full(len(t), pl.pool_start_elev - 20)])
        if pl.breach:
            b, open_ = pl.breach, np.clip((t - t0) / max(pl.breach.formation_hr, 1e-6), 0, 1)
            grown = [open_ * b.bottom_width_ft, np.interp(open_, [0, 1], [built.ground_crest if hasattr(built, "ground_crest") else pl.pool_start_elev, b.bottom_elev]),
                     open_ * b.left_slope, open_ * b.right_slope]
            br = con.create_dataset("Breaching Variables", data=np.column_stack([np.zeros((len(t), 2)), *grown, np.where(t > t0, q_dam, np.nan), np.zeros((len(t), 3))]))
            br.attrs["Breach at Time (Days)"] = t0 / 24
        others = dict(pl.others)
        for k in (k for k in sc.links if k.way.road.kind == "dam"):
            v, _ = other_dam(k, others.get(k.name), t, wave(t, np.array([k.way.road.s]))[:, 0] if pl.sid != "sdf_no_breach" else 0 * t, q_dam)
            g = ser.create_group(f"2D Flow Areas/{AREA}/2D Hyd Conn/{k.name}")  # its breach shows only in the levels: HEC-RAS 6.6 writes "Breaching Variables" for the first breach of a model
            g["Structure Variables"] = v[:, [0, 3, 1, 2]]  # HEC-RAS 6.6 writes other columns first in 2D than in 1D
            g["Structure Variables"].attrs["Variable_Unit"] = np.array([[b"Total Flow", b"cfs"], [b"Weir Flow", b"cfs"], [b"Stage HW", b"ft"], [b"Stage TW", b"ft"]])
        st = ser.create_group("Storage Areas")
        st["Water Surface"] = pool[:, None]
        st.attrs["Name"] = POOL
        su = f.create_group("Results/Unsteady/Summary")
        su.attrs["Solution"], su.attrs["Maximum WSEL Error"], su.attrs["Computation Time Total"] = b"Unsteady Finished Successfully", 0.001, b"00:00:30"
        su.create_group("Volume Accounting").attrs["Error Percent"] = 0.05
    return hdf
