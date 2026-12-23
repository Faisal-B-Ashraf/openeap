"""A stand-in for Ras.exe: result files in the layout HEC-RAS 6.2 writes, with a made-up flood wave running down the valley."""

from pathlib import Path

import numpy as np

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
                n = list(h["Variables"]["ManningsN"])
        k = f"Geometry/2D Flow Areas/{AREA}/Faces Area Elevation Values"
        if k in f:
            del f[k]
        f[k] = np.array([[300.0, 0.0, 0.0, v] for v in n], "float32")
    return ""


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
    pool = np.interp(t, [0, t0, pl.hours], [pl.pool_start_elev, pl.pool_start_elev + (0 if pl.sid == "sunny_day" else 2.0), pl.pool_start_elev - 15])
    wse = low + np.maximum(h, 0.5)
    wse[:, :2] = pool[:, None]
    q = PEAK[pl.sid] * (slow * np.ones((1, len(s))) if pl.sid == "sdf_no_breach" else np.exp(-(((t[:, None] - t0 - 0.25 - r / 5280 / MPH) / 0.4) ** 2)) * np.exp(-r / 60000))
    if pl.sid == "sunny_day":  # no more water than the reservoir holds
        q[:, :2] = PEAK[pl.sid] * np.exp(-(((t[:, None] - t0 - 0.25) / 0.12) ** 2))
    q = np.maximum(q, sc.pilot_cfs)
    hdf.unlink(missing_ok=True)
    with h5py.File(hdf, "w") as f:
        at = np.array([(b"River", b"Below dam", x.rs.encode()) for x in sc.sections], dtype=[("River", "S16"), ("Reach", "S16"), ("RS", "S8")])
        f["Geometry/Cross Sections/Attributes"] = at
        ser = f.create_group("Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series")
        ser["Time"] = t / 24
        ser["Cross Sections/Water Surface"], ser["Cross Sections/Flow"] = wse.astype("float32"), q.astype("float32")
        ser["Storage Areas/Water Surface"] = pool[:, None]
        su = f.create_group("Results/Unsteady/Summary")
        su.attrs["Solution"], su.attrs["Maximum WSEL Error"], su.attrs["Computation Time Total"] = b"Unsteady Finished Successfully", 0.001, b"00:00:05"
        su.create_group("Volume Accounting").attrs["Error Percent"] = 0.05
    return hdf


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
    q_dam = PEAK[pl.sid] * (np.exp(-(((t - t0 - 0.25) / 0.4) ** 2)) if pl.sid != "sdf_no_breach" else np.exp(-(((t - t0) / 3) ** 2)))
    q = np.zeros((len(t), len(faces)), "float32")
    row = np.floor(s / cell).astype(int)
    width = np.bincount(np.maximum(row[: len(c)], 0))
    a, b = faces.T
    down = np.where(row[b] > row[a], 1.0, np.where(row[b] < row[a], -1.0, 0.0)) * (b < len(c))
    att = np.exp(-s[a] / 60000)
    q[:] = q_dam[:, None] * (down * att / np.maximum(width[np.maximum(np.minimum(row[a], row[b]), 0)], 1))[None, :]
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
            br = con.create_dataset("Breaching Variables", data=np.column_stack([np.zeros((len(t), 6)), np.where(t > t0, q_dam, np.nan), np.zeros((len(t), 3))]))
            br.attrs["Breach at Time (Days)"] = t0 / 24
        pool = np.interp(t, [0, t0, pl.hours], [pl.pool_start_elev, pl.pool_start_elev + (0 if pl.sid == "sunny_day" else 2.0), pl.pool_start_elev - 15])
        st = ser.create_group("Storage Areas")
        st["Water Surface"] = pool[:, None]
        st.attrs["Name"] = POOL
        su = f.create_group("Results/Unsteady/Summary")
        su.attrs["Solution"], su.attrs["Maximum WSEL Error"], su.attrs["Computation Time Total"] = b"Unsteady Finished Successfully", 0.001, b"00:00:30"
        su.create_group("Volume Accounting").attrs["Error Percent"] = 0.05
    return hdf
