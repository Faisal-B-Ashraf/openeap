"""The exam on dam models that an official source confirms. Below these dams the 1D model has the cross sections, bridges and roughness of FEMA's own HEC-RAS model (hec/their_model.py), and FEMA's 100-year flood run
through them gives FEMA's published levels within half a foot. Do the checks and the trained part leave such a model alone, and do they notice a mistake that is planted in it?

    python confirmed.py levels <worker> <dam> [...]                     FEMA's 100-year flood on each model against FEMA's levels
    python confirmed.py run <worker> <mistakes a dam> <dam> [...]       the three unaltered floods of each dam, then its mistakes; several workers can share the dams
    RUNS=confirmed_runs python score.py together all                    what the checks, the trained part and both of them ask about

FEMA's levels are those of a steady flood without a dam failure. They confirm the sections, the bridges and the roughness, not the flood of a failure: no official source has levels of that.
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "fema_check")]
os.environ.setdefault("LAB_LIMIT_S", "5400")
import lab  # noqa: E402

os.environ.setdefault("FEMA_HOME", str(lab.JOBS / "confirmed"))
import county  # noqa: E402
import faults  # noqa: E402
import late_faults  # noqa: E402, F401  (adds its mistakes to faults.FAULTS)
import run as fema_run  # noqa: E402

OUT = lab.LAB / "confirmed_runs"
WORLDS = lab.JOBS / "more" / "worlds"  # dams outside the lab's packs, looked up with the live services (openeap init, openeap research)
STEADY = lab.JOBS / "confirmed" / "steady"  # <dam>.json: what HEC-RAS's steady flow makes of FEMA's model there ("stood" in what fema_check.run_1d gives). A project has it from its comparison with FEMA's levels
lab.RUNS, lab.BENCH = OUT, lab.JOBS / "confirmed_bench"
# They cut, drop or mark sections in OpenEAP's own way, which FEMA's text and the bridges that hang on a section can't follow, or they need a ground grid of their own
NOT_HERE = {"sections_narrow", "sections_sparse", "plain_ineffective", "terrain_metres"}


def study_of(dam: str, line: list):
    """FEMA's flood map of the dam's county, as it is in force. The county's database is taken away again: it has up to 200 MB."""
    from openeap.hec import fema_study

    home = fema_run.HOME / "fis"
    f = home / f"{dam}.json"
    if not f.exists():
        where = next(x["county_map"] for x in csv.DictReader((fema_run.SHARED / "dams.csv").open()) if x["nid_id"] == dam)
        have = county.products(home, where)["nfhl"]
        mine = fema_study.own(have, where)
        for x in [mine] if mine else have[:6]:  # a county without a map of its own can have those of its towns, such as Lexington in Kentucky
            z = county.get(county.MAPS + x["product_FILE_PATH"], home / where / "nfhl.zip")
            got = fema_study.study(line, home / where, [])
            z.unlink()
            if got.sections:
                break
        else:
            raise ValueError(f"FEMA has no flood map in digital form for this river ({where}).")
        got.save(f)
    from openeap.hec.fema_check import Study

    return Study.load(f)


class Live:
    """In the place of a dam's pack (world.Pack): a project that OpenEAP looked up with the live services."""

    def __init__(self, folder: Path):
        self.folder = WORLDS / Path(folder).name
        facts = json.loads((self.folder / "research" / "facts.json").read_text(encoding="utf-8"))["facts"]
        self.nid = {x["key"].split(".", 1)[1]: x["value"] for x in facts if str(x.get("key")).startswith("nid.")}


PACKED: dict = {}


def live(dam: str) -> None:
    """Have the lab take this dam from WORLDS, with the live services for the lidar and the land cover."""
    import world
    from openeap.research.sources import Http

    PACKED.setdefault("was", (world.Pack, world.PackHttp, world.make_project))
    there = (WORLDS / dam / "research" / "facts.json").exists()
    world.Pack, world.PackHttp, world.make_project = (Live, lambda pack: Http(), copied) if there else PACKED["was"]  # the lab's own dams can come after one of these


def copied(pack: Live, to: Path) -> None:
    """The looked-up project in the lab's folder, with the rain table that OpenEAP fetches when it runs: the lab computes without the services."""
    import yaml

    from openeap.data import atlas14

    shutil.copytree(pack.folder, to, dirs_exist_ok=True, ignore=shutil.ignore_patterns("out"))
    d = yaml.safe_load((to / "project.yaml").read_text(encoding="utf-8"))
    if not (d.get("hydrology") or {}).get("atlas14_csv"):
        atlas14.fetch(float(d["dam"]["latitude"]), float(d["dam"]["longitude"]), to / "inputs" / "atlas14.csv")
        d["hydrology"] = {**(d.get("hydrology") or {}), "atlas14_csv": "inputs/atlas14.csv"}
        (to / "project.yaml").write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")


class Confirmed(lab.Bench):
    """A dam whose 1D model has FEMA's own sections, bridges and roughness, from FEMA's first section on."""
    ROADS = "open"  # a blocked road takes the place of FEMA's bridge, and then it is no longer the model that FEMA's levels confirm

    def _size(self, r) -> None:
        super()._size(r)
        give(self.key, lab.stages(self.home), self.home)

    def _known(self) -> None:
        super()._known()
        f = self.out / "known.json"
        d = json.loads(f.read_text())
        if "fema" not in d:  # as in context.from_run
            from openeap.hec import their_model

            d["suggested"]["xs_spacing_ft"], d["fema"] = None, their_model.as_given(self.b.scene)
            f.write_text(json.dumps(d))

    def model(self, sid: str, variant: int):
        m = super().model(sid, variant)
        for x in m.b.scene.sections:  # a mistake that is planted in single sections leaves those beside a bridge alone
            x.bank = x.bank or beside(x, m.b.scene.sections)
        return m


def give(dam: str, r, home: Path) -> None:
    """Take FEMA's model into the project."""
    from openeap.hec import fema_check, ras_settings, their_model

    line = fema_run.flowline(home)
    with fema_check.as_in_the_study(r, method="1d"):
        epsg = int(ras_settings.ras(r).values()["epsg"])
    their_model.save(r, study_of(dam, line), fema_run.their_models(dam), epsg, line[len(line) // 2])
    if (f := STEADY / f"{dam}.json").exists():
        their_model.keep_stood(r, json.loads(f.read_text(encoding="utf-8")))


def beside(x, sections: list) -> bool:
    i = next(i for i, y in enumerate(sections) if y is x)
    has = lambda y: y.theirs is not None and bool(y.theirs.after or y.theirs.aside)  # noqa: E731
    return has(x) or (i > 0 and has(sections[i - 1]))


def carried(do):
    """HEC-RAS gets a section of FEMA's as the text of FEMA's own file. What a mistake changes in it has to go into that text. Ground that comes from another section brings its ineffective areas and obstructions along, as it
    does when somebody copies a section in HEC-RAS."""
    from openeap.hec.ras_files import fit

    def planted(m, rng):
        sections = list(m.b.scene.sections) if m.kind == "1d" else []
        was = {id(x): (x.sta.copy(), x.z.copy(), list(x.n), x.banks, x.theirs) for x in sections}
        did = do(m, rng)
        for x in m.b.scene.sections if m.kind == "1d" else ():
            old = was.get(id(x))
            if x.theirs is None or old is not None and np.array_equal(old[0], x.sta) and np.array_equal(old[1], x.z) and old[2] == list(x.n) and old[3] == x.banks:
                continue
            of = next((q[4] for k, q in was.items() if k != id(x) and q[4] is not None and np.array_equal(q[0], x.sta) and np.array_equal(q[1], x.z)), None) if old is None or not np.array_equal(old[1], x.z) else None
            of = of or x.theirs
            lo = float(of.sta[0])
            sta = np.round(x.sta + lo, 4)  # HEC-RAS takes a bank only where a station stands: the same number, to the last digit
            banks = tuple(float(sta[np.abs(x.sta - q).argmin()]) for q in x.banks)
            body = ["Bank Sta=" + ",".join(fit(q).strip() for q in banks) if y.startswith("Bank Sta=") else y for y in of.body]
            x.theirs = replace(x.theirs, sta=sta, z=x.z, n=[(round(a + lo, 4), v) for a, v in x.n], banks=banks, body=body)
        return did
    return planted


def plan(dams: list[str], many: int) -> dict[str, list[str]]:
    """{dam: its mistakes, each in one of the floods in which it can show}. They go round, so that every kind comes up equally often."""
    names = [k for k, f in faults.FAULTS.items() if "1d" in f.kinds and k not in NOT_HERE]
    names = [names[i] for i in np.random.default_rng(28).permutation(len(names))]
    out = {}
    for i, dam in enumerate(dams):
        mine = [names[(i * many + j) % len(names)] for j in range(many)]
        out[dam] = [f"{np.random.default_rng(lab.seed('confirmed', dam, k)).choice(faults.FAULTS[k].runs)}.0.{k}" for k in mine]
    return out


def levels(dam: str, bench, say) -> dict:
    """FEMA's 100-year flood on FEMA's sections, as OpenEAP writes them: how far from FEMA's levels."""
    from openeap.hec import fema_check, their_model

    r = lab.stages(bench.home)
    epsg = int(bench.v["epsg"])
    m = their_model.load(r, epsg)
    res = fema_check.run_1d(r, m.study, bench.prog, say, http=bench.http, name="fema_confirmed", farthest_mi=fema_run.FARTHEST_MI, theirs=(m.reaches, m.flows))
    d = [x["diff_ft"] for x in res["table"] if x.get("counts", True)]
    return {"dam": dam, "sections": len(d), "within_half_a_foot": sum(abs(x) <= 0.5 for x in d), "mean_ft": round(float(np.mean(d)), 2) if d else None, "worst_ft": max(d, key=abs) if d else None}


def main() -> None:
    what, worker, *rest = sys.argv[1:]
    dams = rest[1:] if what == "run" else rest
    for f in faults.FAULTS.values():
        f.do = carried(f.do)
    mistakes = plan([*DAMS, *(d for d in dams if d not in DAMS)], int(rest[0])) if what == "run" else {}
    for dam in dams:
        folder = OUT / f"{dam}_1d"
        folder.mkdir(parents=True, exist_ok=True)
        say = lambda s: print(time.strftime("%H:%M:%S"), worker, dam, str(s)[:300], flush=True)  # noqa: E731
        with open(folder / "claim", "w") as claim:
            try:
                fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue
            cases = ["sunny_day.0", "sdf.0", "sdf_no_breach.0", *mistakes.get(dam, [])]
            if what == "run" and all((folder / f"{c}.json").exists() for c in cases):
                continue
            live(dam)
            try:
                bench = Confirmed(dam, "1d", worker, say)
            except Exception as e:  # noqa: BLE001 (such as a public service that does not answer: the other dams don't need it)
                say(f"no model: {type(e).__name__}: {e}")
                continue
            if what == "levels":
                out = levels(dam, bench, say)
                (folder / "levels.json").write_text(json.dumps(out))
                say(out)
                continue
            for c in cases:
                if not (folder / f"{c}.json").exists():
                    n = bench.case(c)
                    say(f"{c}: " + ("skipped" if n.get("skipped") else "ok" if n.get("ok") else str(n.get("error") or n.get("lab_error"))[:200]) + f", {n.get('s', 0)} s, {n.get('did', '')}")


DAMS = [x.split()[0] for x in (HERE / "confirmed.txt").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]  # FEMA's own model lies on their rivers, and OpenEAP's run of it gives FEMA's levels

if __name__ == "__main__":
    main()
