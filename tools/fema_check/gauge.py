"""FEMA's own HEC-RAS model at flows that were measured at a USGS gauge: the level it gives there against the level read on the gauge.

    python gauge.py <worker> <geometry .g01> <flow .f01> <its EPSG> <gauge number> [datum of the gauge in NAVD88, ft] [first year]

FEMA's model stays as it is; only its flows change. Each measured flood is one steady profile: FEMA's 10-year flows times one number, so that the gauge's place has the measured flow.
The lower end gets normal depth. A second run with half that slope there shows whether the gauge feels it."""

from __future__ import annotations

import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np

USGS = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
PLAN = """Plan Title=Measured floods
Program Version=6.60
Short Identifier=Measured
Geom File=g01
Flow File=f01
Subcritical Flow
K Sum by GR= 0 
Std Step Tol= 0.01 
Critical Tol= 0.01 
Num of Std Step Trials= 20 
Max Error Tol= 0.3 
Flow Tol Ratio= 0.001 
Split Flow NTrial= 30 
Split Flow Tol= 0.02 
Split Flow Ratio= 0.02 
Friction Slope Method= 1 
Parabolic Critical Depth
Encroach Param=-1 ,0,0, 0 
Computation Interval=5SEC
{over}Run HTab= 1 
Run UNet= 0 
Run Sediment= 0 
Run PostProcess= 1 
Run WQNet= 0 
Run RASMapper= 0 
"""
PROJECT = "Proj Title=Measured floods\nCurrent Plan=p01\nDefault Exp/Contr=0.3,0.1\nEnglish Units\nGeom File=g01\nFlow File=f01\nPlan File=p01\n"


def ask(what: str) -> dict:
    with urllib.request.urlopen(f"{USGS}/{what}", timeout=60) as r:
        return json.load(r)


def measured(gauge: str) -> list[dict]:
    """Floods with flow and gauge height: yearly peaks and measurements by hand."""
    out = []
    for kind, key in (("peaks", lambda p: p["time"]), ("field-measurements", lambda p: p.get("field_visit_id") or p["time"])):
        visits: dict = {}
        for f in ask(f"{kind}/items?f=json&monitoring_location_id=USGS-{gauge}&limit=5000")["features"]:
            p = f["properties"]
            if p["parameter_code"] in ("00060", "00065") and p["value"] is not None:
                v = visits.setdefault(key(p), {"kind": kind, "day": p["time"][:10], "notes": set()})
                v[p["parameter_code"]] = float(p["value"])
                v["notes"] |= set(p.get("qualifier") or [])
        out += [{"kind": v["kind"], "day": v["day"], "cfs": v["00060"], "stage_ft": v["00065"], "notes": sorted(v["notes"])} for v in visits.values() if "00060" in v and "00065" in v]
    return sorted(out, key=lambda v: -v["cfs"])


def their_flows(text: str) -> tuple[list[str], list[tuple[str, float]], list[str]]:
    """Of a steady flow file: river and reach, the first profile's flow from each river station on, and its gates."""
    lines = text.replace("\r\n", "\n").split("\n")
    rows = [(x.split("=")[1].split(","), float(lines[i + 1][:8])) for i, x in enumerate(lines) if x.startswith("River Rch & RM=")]
    if len({tuple(r[:2]) for r, _ in rows}) != 1:
        raise ValueError("more than one reach in this model")
    gates = [y for i, x in enumerate(lines) if x.startswith("Gate Openings=") for y in (x, lines[i + 1][:16])]
    return rows[0][0][:2], [(r[2], q) for r, q in rows], gates


def write(folder: Path, geometry: Path, flow: Path, place: float, cfs: list[float], slope: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    prj = folder / "gauge.prj"
    (river, reach), rows, gates = their_flows(flow.read_bytes().decode("cp1252"))
    number = lambda rs: float(re.sub("[^0-9.]", "", rs))  # noqa: E731
    at = next(q for rs, q in reversed(rows) if number(rs) >= place)
    table = lambda v: ["".join(f"{x:8.6g}" for x in v[i:i + 10]) for i in range(0, len(v), 10)]  # noqa: E731
    out = ["Flow Title=Measured floods", "Program Version=6.60", f"Number of Profiles= {len(cfs)} ", "Profile Names=" + ",".join(f"M{i}" for i in range(1, len(cfs) + 1))]
    for rs, q in rows:
        out += [f"River Rch & RM={river},{reach},{rs}", *table([round(q / at * c, 1) for c in cfs])]
    for i in range(1, len(cfs) + 1):
        out += [f"Boundary for River Rch & Prof#={river},{reach}, {i} ", "Up Type= 0 ", "Dn Type= 3 ", f"Dn Slope={slope:g}"]
    for name, first in zip(gates[::2], gates[1::2]):
        out += [name, *table([float(first[:8]), float(first[8:])] * len(cfs))]
    text = geometry.read_bytes().decode("cp1252").replace("\r\n", "\n")
    over = [x.split("=")[1].split(",")[1].strip() for x in text.split("\n") if x.startswith("Type RM Length L Ch R = 6")]
    plan = PLAN.format(over="".join(f"Optimized Weir={river},{reach},{rs:<8}\n" for rs in over))
    for f, t in ((prj, PROJECT), (prj.with_suffix(".p01"), plan), (prj.with_suffix(".f01"), "\n".join(out) + "\n"), (prj.with_suffix(".g01"), text)):
        f.write_bytes(t.replace("\n", "\r\n").encode("cp1252"))
    return prj


def sections_beside(geometry: Path, epsg: int, lon: float, lat: float) -> tuple[str, str, float, float]:
    """The sections above and below the gauge, how far it stands between them (0 to 1), and from the nearer one, ft. FEMA's reach lengths are not asked."""
    from shapely.geometry import LineString, Point

    from openeap.hec import their_model
    from openeap.hec.ras_scene import projection

    p = Point(*projection(epsg).transform(lon, lat))
    reach = max(their_model.read(geometry), key=lambda r: len(r.sections))
    d = np.array([LineString(x.line).distance(p) for x in reach.sections])
    i = int(np.argmin(d))
    up = max(i - 1, 0) if i and (i + 1 == len(d) or d[i - 1] < d[i + 1]) else i
    down = min(up + 1, len(d) - 1)
    return reach.sections[up].rs, reach.sections[down].rs, float(d[up] / max(d[up] + d[down], 1e-9)), float(d[i])


def levels(hdf: Path, up: str, down: str, share: float) -> tuple[np.ndarray, np.ndarray]:
    import h5py

    with h5py.File(hdf) as f:
        rs = [x["RS"].decode().strip() for x in f["Geometry/Cross Sections/Attributes"][()]]
        g = f["Results/Steady/Output/Output Blocks/Base Output/Steady Profiles/Cross Sections"]
        w, q = g["Water Surface"][()].astype(float), g["Flow"][()].astype(float)
    a, b = (next(i for i, x in enumerate(rs) if x.strip("*") == s.strip("* ")) for s in (up, down))
    return w[:, a] * (1 - share) + w[:, b] * share, q[:, a]


def main() -> None:
    import cloudras

    from openeap.hec import ras_run

    worker, geometry, flow, epsg, gauge = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    site = ask(f"monitoring-locations/items/USGS-{gauge}?f=json")
    p = site["properties"]
    datum = float(sys.argv[6]) if len(sys.argv) > 6 else p["altitude"] if p["vertical_datum"] == "NAVD88" else None
    if datum is None:
        raise SystemExit(f"The gauge's datum is {p['altitude']} {p['vertical_datum']}: give it in NAVD88.")
    first = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    floods = [x for x in measured(gauge) if int(x["day"][:4]) >= first][:15]
    up, down, share, off = sections_beside(geometry, epsg, *site["geometry"]["coordinates"])
    print(gauge, p["monitoring_location_name"], f"datum {datum} NAVD88; between {up} and {down} ({share:.2f}), {off:.0f} ft from the nearer one", flush=True)
    cloudras.start(worker, "/home/user/lab/jobs")
    prog, got = cloudras.use(worker), []
    for slope in (0.001, 0.0005):
        folder = Path("/home/user/lab/jobs/gauge") / f"{gauge}_{geometry.parent.name}_{geometry.stem}"
        shutil.rmtree(folder, ignore_errors=True)
        prj = write(folder, geometry, flow, float(re.sub("[^0-9.]", "", up)), [x["cfs"] for x in floods], slope)
        got.append(levels(ras_run.compute(prog, prj, 1, 600), up, down, share))
    for x, w, q, w2 in zip(floods, *got[0], got[1][0]):
        x |= {"measured_ft": round(datum + x["stage_ft"], 2), "model_ft": round(float(w), 2), "diff_ft": round(float(w) - datum - x["stage_ft"], 2), "model_cfs": round(float(q)), "other_end_ft": round(float(w2 - w), 2)}
        print(x)


if __name__ == "__main__":
    main()
