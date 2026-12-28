"""Stands in for HEC-HMS on models that OpenEAP did not make: a small project in HEC-HMS's own files, and a plain computation of it (loss, unit hydrograph, translation, level pool)."""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import numpy as np

from openeap.hec.hms_read import Model, Ran

DT = 0.25
ACFT = 3600 / 43560
CURVE = (np.array([600.0, 620.0, 640.0, 660.0]), np.array([0.0, 900.0, 4000.0, 10500.0]))

HMS = """Project: Mill
     Description: two watersheds, a creek and a dam
     Version: 4.12
     Filepath Separator: \\
     DSS File Name: Mill.dss
End:

Basin: Existing
     Filename: Existing.basin
End:

Precipitation: PMP
     Filename: PMP.met
End:

Control: Three days
     FileName: Three_days.control
End:
"""
BASIN = """Basin: Existing
     Version: 4.12
     Unit System: English
End:

Subbasin: Upper Creek
     Area: 6
     Downstream: Creek

     Discretization: None
     File: Existing.sqlite

     LossRate: Initial+Constant
     Percent Impervious Area: 2
     Initial Loss: 0.5
     Constant Loss Rate: 0.1

     Transform: Clark
     Time of Concentration: 3
     Storage Coefficient: 3

     Baseflow: Recession
     Recession Factor: 0.8
     Initial Flow/Area Ratio: 2
End:

Subbasin: Lake Side
     Area: 2
     Downstream: Mill Pond

     Discretization: None
     File: Existing.sqlite

     LossRate: Initial+Constant
     Percent Impervious Area: 5
     Initial Loss: 0.5
     Constant Loss Rate: 0.1

     Transform: Clark
     Time of Concentration: 1.8
     Storage Coefficient: 1.8

     Baseflow: Recession
     Recession Factor: 0.8
     Initial Flow/Area Ratio: 2
End:

Reach: Creek
     Downstream: Mill Pond

     Route: Muskingum
     Muskingum K: 1
     Muskingum x: 0.2
     Muskingum Steps: 4
End:

Reservoir: Mill Pond

     Route: Controlled Outflow
     Routing Curve: Elevation-Storage
     Initial Elevation: 638
     Elevation-Storage Table: Pond

     Spillway: Broad-Crested Spillway
     Spillway Crest Elevation: 638
     Spillway Crest Length: 150
     Spillway Coefficient: 3.1
     End Spillway:

     Dam Top: Level Dam
     Overflow Coefficient: 2.7
     Top Length: 900
     Top Elevation: 652
     End Dam Top:
End:
"""
MET = """Meteorology: PMP
     Precipitation Method: Specified Average
     Snowmelt Method: None
     Use Basin Model: Existing
End:

Subbasin: Upper Creek
     Gage: PMP 6 sq mi
End:

Subbasin: Lake Side
     Gage: PMP 6 sq mi
End:
"""
CONTROL = """Control: Three days
     Start Date: 31 May 2001
     Start Time: 24:00
     End Date: 3 June 2001
     End Time: 24:00
     Time Interval: 15
End:
"""
RUN = """Run: PMF
     Log File: PMF.log
     DSS File: PMF.dss
     Last Execution Date: 5 March 2020
     Last Execution Time: 10:11:12
     Basin: Existing
     Precip: PMP
     Control: Three days
End:

Run: Older
     Log File: Older.log
     DSS File: C:\\models\\Older.dss
     Last Execution Date: 4 March 2020
     Last Execution Time: 23:00:00
     Basin: Existing
     Precip: PMP
     Control: Three days
End:
"""
GAGE = """Gage Manager: Mill
End:

Gage: PMP 6 sq mi
     Gage Type: Precipitation
     Data Source Type: External DSS
     Variant: Variant-1
       DSS File Name: rain\\pmp.dss
       DSS Pathname: //PMP/PRECIP-INC/01JUN2001/15MIN/HMR/
     End Variant: Variant-1
End:
"""
PDATA = """Table: Pond
     Table Type: Elevation-Storage
     X-Units: FT
     Y-Units: ACRE-FT
     DSS File: Mill.dss
     Pathname: //Pond/ELEVATION-STORAGE///TABLE/
End:
"""


def project(folder: Path, *changes: tuple[str, str]) -> Path:
    """The project's files, each change (old, new) made wherever it stands. Written with Windows' line ends, as HEC-HMS does there."""
    folder.mkdir(parents=True, exist_ok=True)
    files = {"Mill.hms": HMS, "Existing.basin": BASIN, "PMP.met": MET, "Three_days.control": CONTROL, "Mill.run": RUN, "Mill.gage": GAGE, "Mill.pdata": PDATA}
    for old, new in changes:
        assert any(old in t for t in files.values()), old
        files = {f: t.replace(old, new) for f, t in files.items()}
    for f, t in files.items():
        (folder / f).write_bytes(t.replace("\n", "\r\n").encode("cp1252"))
    return folder / "Mill.hms"


def square(sqmi: float, at: float = 1_000_000.0) -> bytes:
    """A square of this size in feet, as OGC's well-known binary."""
    a = 5280 * sqmi**0.5
    return struct.pack("<BIII", 1, 3, 1, 5) + np.array([[at, at], [at + a, at], [at + a, at + a], [at, at + a], [at, at]], "<f8").tobytes()


def line(miles: float, at: float = 1_000_000.0) -> bytes:
    """A river of this length in two pieces, one to the east and one to the north, as OGC's well-known binary."""
    a = 5280 * miles / 2
    one, two = (struct.pack("<BII", 1, 2, 2) + np.array(p, "<f8").tobytes() for p in ([[at, at], [at + a, at]], [[at + a, at], [at + a, at + a]]))
    return struct.pack("<BII", 1, 5, 2) + one + two


def map_file(folder: Path, sizes: dict[str, float], reaches: dict[str, float] = {}, srs: str = 'PROJCS["Feet",GEOGCS["NAD83",UNIT["Degree",0.0174532925199433]],PROJECTION["Lambert"],UNIT["Foot_US",0.3048006096012192]]') -> None:
    db = sqlite3.connect(folder / "Existing.sqlite")
    db.execute("CREATE TABLE spatial_ref_sys (srid INTEGER, srtext TEXT)")
    db.execute("INSERT INTO spatial_ref_sys VALUES (50000, ?)", (srs,))
    db.execute("CREATE TABLE subbasin2d (ogc_fid INTEGER, GEOMETRY BLOB, name TEXT)")
    db.executemany("INSERT INTO subbasin2d VALUES (1, ?, ?)", [(square(a), n) for n, a in sizes.items()])
    db.execute("CREATE TABLE reach2d (ogc_fid INTEGER, GEOMETRY BLOB, name TEXT)")
    db.executemany("INSERT INTO reach2d VALUES (1, ?, ?)", [(line(a), n) for n, a in reaches.items()])
    db.commit()
    db.close()


def storm(depth: float = 24.0, hours: float = 24.0, begin: float = 6.0, dt: float = DT) -> tuple[np.ndarray, np.ndarray]:
    """(hours at the end of each step, inches in it): the heaviest hour brings 35% of the day."""
    t = np.arange(dt, begin + hours + dt / 2, dt)
    mid = begin + hours / 2
    share = np.exp(-np.abs(t - dt / 2 - mid) / 1.15) + 0.03
    share[t <= begin] = 0
    return t, depth * share / share.sum()


def _unit(tc: float, r: float, sqmi: float, dt: float) -> np.ndarray:
    """Clark's unit hydrograph, cfs per inch of rain that runs off."""
    x = np.clip(np.arange(0, max(tc, dt) + dt, dt) / max(tc, dt), 0, 1)
    seen = np.where(x < 0.5, 1.414 * x**1.5, 1 - 1.414 * (1 - x) ** 1.5)
    into = np.diff(np.append(seen, 1.0)) * sqmi * 645.33 / dt
    c = dt / (max(r, 1e-6) + dt / 2) if r > dt / 2 else 1.0
    q, out = 0.0, []
    for i in range(int((max(tc, dt) + 8 * max(r, dt)) / dt) + 4):
        q += c * ((into[i] if i < len(into) else 0.0) - q)
        out.append(q)
    return np.array(out)


def compute(m: Model, depth: float = 24.0, gage: tuple[np.ndarray, np.ndarray] | None = None, curve=CURVE, said: str = "") -> Ran:
    """The run, as hms_read.compute gives it back."""
    dt = m.dt_min / 60
    n = int(round(m.hours / dt)) + 1
    t = np.arange(n) * dt
    gt, gx = gage if gage is not None else storm(depth)
    late = (m.begin - _start()).total_seconds() / 3600
    falls = np.concatenate([[0.0], np.cumsum(gx)])
    fall = np.interp(t + late, np.concatenate([[0.0], gt]), falls)
    rain = np.diff(np.concatenate([[fall[0]], fall]))
    series, graphs, flow = {}, {}, {}
    put = lambda e, what, x: series.__setitem__((e.upper(), what), np.asarray(x, float))  # noqa: E731
    order = [*m.of("Subbasin"), *m.of("Reach"), *m.of("Junction"), *m.of("Reservoir")]
    for e in order:
        if e.kind == "Subbasin":
            own = rain if m.rain_gages.get(e.name) else rain * 0
            left, off = max(e.num("Initial Loss"), 0.0) if e.num("Initial Loss") == e.num("Initial Loss") else 0.0, np.zeros(n)
            paved, rate = e.num("Percent Impervious Area") / 100, e.num("Constant Loss Rate")
            for i, x in enumerate(own):
                a = min(left, x)
                left -= a
                off[i] = (1 - paved) * max(x - a - (rate if rate == rate else 0.0) * dt, 0) + paved * x
            put(e.name, "PRECIP-LOSS", own - off)
            put(e.name, "PRECIP-EXCESS", off)
            u = _unit(e.num("Time of Concentration"), e.num("Storage Coefficient"), e.num("Area"), dt)
            graphs[e.name.upper()] = u
            base = np.full(n, e.num("Initial Flow/Area Ratio") * e.num("Area"))
            flow[e.name] = np.convolve(off, u)[:n] + base
            put(e.name, "FLOW-BASE", base)
        else:
            into = np.sum([flow[x.name] for x in m.elements.values() if x.down == e.name and x.name in flow] or [np.zeros(n)], axis=0)
            put(e.name, "FLOW-COMBINE", into)
            if e.kind == "Reach":
                flow[e.name] = np.interp(t - e.num("Muskingum K"), t, into)
            elif e.kind == "Reservoir":
                flow[e.name], z, v = _pool(e, into, t, curve)
                put(e.name, "ELEVATION", z)
                put(e.name, "STORAGE", v)
            else:
                flow[e.name] = into
        put(e.name, "FLOW", flow[e.name])
    inside = (gt > late + 1e-9) & (gt <= late + m.hours + 1e-9)
    steps = np.diff(gx[gx > 0])
    gages = {g: {"step_min": round(60 * float(gt[1] - gt[0]), 3), "total_in": float(gx.sum()), "in_run_in": float(gx[inside].sum()), "hours": float(gt[gx > 0][-1] - gt[gx > 0][0]), "gaps": 0,
                 "last_in": float(gx[gx > 0][-1]), "only_grows": bool((steps >= 0).all() and (steps > 0).sum() >= 5)} for gs in m.rain_gages.values() for g in gs if gx.sum() > 0}
    tables = {e.block.get("Elevation-Storage Table"): curve for e in m.of("Reservoir")}
    return Ran(m, t, series, graphs, tables, gages, said, "4.13")


def _start():
    from datetime import datetime

    return datetime(2001, 6, 1)


def _pool(e, into, t, curve):
    weirs = [(p.num("Spillway Crest Elevation"), p.num("Spillway Crest Length") * p.num("Spillway Coefficient")) for p in e.block.parts("Spillway")]
    weirs += [(p.num("Top Elevation"), p.num("Top Length") * p.num("Overflow Coefficient")) for p in e.block.parts("Dam Top")]
    v = float(np.interp(e.num("Initial Elevation"), *curve))
    out, z_, v_ = [], [], []
    dt, k = float(t[1] - t[0]), 60
    for i in range(len(t)):
        z = float(np.interp(v, curve[1], curve[0]))
        q = sum(c * max(z - a, 0) ** 1.5 for a, c in weirs)
        out.append(q), z_.append(z), v_.append(v)
        if i + 1 < len(t):
            for j in range(k):
                z = float(np.interp(v, curve[1], curve[0]))
                qi = into[i] + (into[i + 1] - into[i]) * (j + 0.5) / k
                v = max(v + (qi - sum(c * max(z - a, 0) ** 1.5 for a, c in weirs)) * dt / k * ACFT, 0.0)
    return np.array(out), np.array(z_), np.array(v_)
