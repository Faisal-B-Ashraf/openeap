"""OpenEAP's models of the lab's dams against FEMA's studies, dam by dam, with nothing but project files, HEC-RAS and FEMA's public downloads.

    python run.py <worker> <NID,NID,...|file> [name] [json of HEC-RAS variables] [1d|2d]

SHARED holds dams.csv (dam, FEMA's county map) and results/<name>/<NID>_1d.json (_2d.json), one file a dam, in one form. A dam that has a result of that name is passed over, so a run that was cut off goes on.
Several workers may share a list: each takes the next dam nobody has claimed."""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path

import county as C
import report
import study as St

SHARED = Path(os.environ.get("FEMA_SHARED", "/mnt/project-files/openeap/fema-check"))
PACKS = Path(os.environ.get("FEMA_PACKS", "/mnt/project-files/openeap/lab/packs"))
HOME = Path(os.environ.get("FEMA_HOME", "/home/user/lab"))
FARTHEST_MI = float(os.environ.get("FEMA_FARTHEST_MI", 6.0))  # the lab's models go no further


MI_PER_DEGREE = 69.0
LIKE = 1.6  # how far the drainage area at the middle section may lie outside the table's rows


def project(nid: str) -> Path:
    """The dam's folder with project.yaml and research, out of its pack."""
    to = HOME / "jobs" / "packs" / nid
    if not to.exists():
        with tarfile.open(PACKS / f"{nid}.tar") as t:
            t.extractall(to, filter="data")
    folder = next(to.glob(f"worlds*/{nid}"))
    if (f := SHARED / "bridges" / f"{nid}.json").exists():  # the packs were made where the National Bridge Inventory could not be asked (bridges.py)
        log = folder / "research" / "facts.json"
        facts = json.loads(log.read_text(encoding="utf-8"))
        roads = next((x for x in facts["facts"] if x.get("key") == "downstream.road_crossings"), None)
        if roads is not None and roads["value"] != (new := json.loads(f.read_text(encoding="utf-8"))):
            roads["value"] = new
            log.write_text(json.dumps(facts), encoding="utf-8")
    return folder


def flowline(folder: Path) -> list:
    facts = json.loads((folder / "research" / "facts.json").read_text())["facts"]
    return next(f["value"] for f in facts if (f.get("field") or f.get("key")) == "watershed.downstream_flowline")


def their_models(nid: str) -> list[tuple[Path, Path]]:
    """FEMA's own models on this dam's river (models.py), each stretch once: the one with the most sections there first, others where they go on."""
    home = SHARED / "models" / nid
    if not (home / "models.json").exists():
        return []
    out, have = [], []
    for m in sorted(json.loads((home / "models.json").read_text())["models"], key=lambda m: -m["sections"]):
        shared = sum(max(min(m["to_mi"], b) - max(m["from_mi"], a), 0.0) for a, b in have)
        if m["flow"] and shared <= 0.1 * max(m["to_mi"] - m["from_mi"], 0.01):
            have.append((m["from_mi"], m["to_mi"]))
            out.append((home / f"{m['n']}.g01", home / f"{m['n']}.f01"))
    return out


def flows_of_the_report(line: list, s, folder: Path, area_at) -> list[dict]:
    """The report's flows of the study's streams (report.py), but only of those whose drainage areas there are like ours: a table that was read wrong gives another stream's."""
    from shapely.geometry import LineString

    wide = math.cos(math.radians(line[0][1]))
    ours, out = LineString([(q[0] * wide, q[1]) for q in line]), []
    for name in sorted({x.stream for x in s.sections if x.stream}):
        lines = [(x, LineString([(q[0] * wide, q[1]) for q in x.line])) for x in s.sections if x.stream == name and len(x.line) > 1]
        miles = [ours.project(k.intersection(ours).centroid) * MI_PER_DEGREE for _, k in lines if k.intersects(ours)]
        rows = report.nodes(folder, {name: lines[0][0].line[0]}) if miles else []
        areas = sorted(area_at(m) for m in miles)
        if rows and min(x["sqmi"] for x in rows) / LIKE <= areas[len(areas) // 2] <= max(x["sqmi"] for x in rows) * LIKE:
            out += rows
    return out


def flows_of_the_model(m, streams: set[str], to) -> list[dict]:
    """The flow of FEMA's own flow file at each section of its model, as places like those in a report's summary of discharges."""
    out = []
    for x in (x for reach in m.reaches for x in reach.sections):
        if (q := m.flows.get(id(x.body))) is not None:
            at = to.transform(*x.line.mean(axis=0), direction="INVERSE")
            out += [{"stream": name, "at": [float(v) for v in at], "cfs": q} for name in streams]
    return out


def one(nid: str, where: str, prog, name: str, way: str = "1d", on_theirs: bool = False, **ras) -> dict:
    from openeap.hec import fema_check as F
    from openeap.hec.ras_scene import Reach
    from openeap.pipeline import Run, stage_breach, stage_hydrology, stage_intake
    from openeap.project import Project

    t0, home = time.time(), HOME / "fis"
    folder = project(nid)
    lost = C.fetch(home, where)
    s = St.study(flowline(folder), home / where)
    r = Run(Project.load(folder / "project.yaml"), folder / "out")
    for stage in (stage_intake, stage_hydrology, stage_breach):
        stage(r)
    if not on_theirs and not any(x.flow_from_to for x in s.sections):  # the database gives no flow: those in the text of the report, where somebody has fetched it
        s.nodes += flows_of_the_report(flowline(folder), s, home / where, Reach.of(r).area_at)
    if on_theirs:
        from openeap.hec import ras_settings, their_model

        if not (pairs := their_models(nid)):
            raise ValueError("FEMA's library has no model of this river to download")
        line = flowline(folder)
        with F.as_in_the_study(r, method="1d"):
            epsg = int(ras_settings.ras(r).values()["epsg"])
        their_model.save(r, s, pairs, epsg, line[len(line) // 2])
        m = their_model.load(r, epsg)
        if not any(x.flow_from_to for x in s.sections):  # the county's tables give levels without a flow: FEMA's model itself has it
            s.nodes += flows_of_the_model(m, {x.stream for x in s.sections}, F.projection(epsg))
        ras = {"theirs": (m.reaches, m.flows), **ras}
        if way == "2d" and (f := SHARED / "results" / "th" / f"{nid}_1d.json").exists():  # what FEMA's model loses over the banks, as the 1D run computed it
            ras["flow_along"] = json.loads(f.read_text()).get("flow_along")
    res = (F.run_1d if way == "1d" else F.run_2d)(r, s, prog, lambda x: print(f"   [{time.time() - t0:.0f}] {str(x)[:200]}", flush=True), name=f"fema_{name}_{way}", farthest_mi=FARTHEST_MI, **({"terrain_ft": 5, **ras} if way == "1d" else ras))
    keep = {k: v for k, v in res.items() if k not in ("built", "result")}
    return {"dam": nid, "county": where, "streams": s.stream, "datum": s.datum, "missing": lost, "their_roughness": s.roughness, "seconds": round(time.time() - t0), **keep}


def main() -> None:
    import cloudras

    worker, which, name = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "first")
    ras = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}  # with "on_theirs": true: on the sections and bridges of FEMA's own model
    way = sys.argv[5] if len(sys.argv) > 5 else "1d"
    if way == "1d":
        os.environ["CLOUDRAS_NATIVE"] = ""  # HEC's Linux solver is for unsteady flow only
    maps = {x["nid_id"]: x["county_map"] for x in csv.DictReader((SHARED / "dams.csv").open())}
    dams = Path(which).read_text().split() if Path(which).exists() else which.split(",")
    out, claims = SHARED / "results" / name, HOME / "claims" / f"{name}_{way}"
    out.mkdir(parents=True, exist_ok=True)
    claims.mkdir(parents=True, exist_ok=True)
    cloudras.start(worker, str(HOME / "jobs"))
    prog = cloudras.use(worker)
    for nid in dams:
        f = out / f"{nid}_{way}.json"
        if f.exists():
            continue
        try:
            os.close(os.open(claims / nid, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        print(nid, flush=True)
        try:
            res = one(nid, maps[nid], prog, name, way, **ras)
        except Exception as e:  # noqa: BLE001 (one dam must not end the others)
            traceback.print_exc()
            res = {"dam": nid, "county": maps.get(nid), "error": f"{type(e).__name__}: {str(e)[:500]}"}
        f.write_text(json.dumps(res, indent=1))
        d = [x["diff_ft"] for x in res.get("table", [])]
        print(nid, f"{sum(abs(x) <= 0.5 for x in d)} of {len(d)} within 0.5 ft, mean {sum(d) / len(d):+.2f}, worst {max(d, key=abs):+.2f}, {res['seconds']} s" if d else res.get("error", "no section of the study in the model"), flush=True)


if __name__ == "__main__":
    main()
