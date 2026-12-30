"""The road crossings of the lab's dams with the bridges of the National Bridge Inventory: the packs were made in a place that could not ask it.

    python bridges.py [<NID>,<NID>,...]

SHARED/bridges/<NID>.json: the value of the fact downstream.road_crossings, as OpenEAP's research makes it today. run.py puts it into the dam's folder."""

from __future__ import annotations

import csv
import json
import sys
import tarfile

import yaml
from run import PACKS, SHARED

from openeap.research import downstream as DS
from openeap.research import sources as S


def crossings(nid: str, http) -> list[dict]:
    with tarfile.open(PACKS / f"{nid}.tar") as t:
        files = {x.name.rsplit("/", 1)[-1]: x for x in t if x.name.endswith(("research/facts.json", "project.yaml"))}
        facts = {f["key"]: f["value"] for f in json.loads(t.extractfile(files["facts.json"]).read())["facts"]}
        dam = yaml.safe_load(t.extractfile(files["project.yaml"]).read())["dam"]
    flood, roads = facts["downstream.screening_flood"], facts["downstream.road_crossings"]
    names = [dam.get("river")] + list(facts.get("downstream.mainstem_names") or [])
    corridor = DS.Corridor(flood, facts["watershed.downstream_flowline"], dam["longitude"], dam["latitude"])
    return sorted(roads + DS.bridges(http, corridor, flood, roads, names), key=lambda c: c["river_mile"])


def main() -> None:
    dams = sys.argv[1].split(",") if len(sys.argv) > 1 else [x["nid_id"] for x in csv.DictReader((SHARED / "dams.csv").open())]
    out, http = SHARED / "bridges", S.Http()
    out.mkdir(parents=True, exist_ok=True)
    for nid in dams:
        if not (f := out / f"{nid}.json").exists():
            x = crossings(nid, http)
            f.write_text(json.dumps(x), encoding="utf-8")
            print(nid, len(x), "crossings,", sum(bool(c.get("bridges")) for c in x), "with a bridge on record", flush=True)


if __name__ == "__main__":
    main()
