"""Run the lab: every dam as an unaltered model first, then the same model with one mistake in it. One process per HEC-RAS worker.

    python lab.py work <worker> <minutes> [pass]     take the next dam that nobody has, run its models, write one small file per run
    python lab.py one <dam> <1d|2d> <worker> [case ...]
    python lab.py state

A run that is already on disk is not made again, so the work can stop and go on at any time. A case is named <flood>.<variant>[.<mistake>];
variant 0 is the model as OpenEAP suggests it, 1 to 3 are what careful modelers would choose differently.
LAB_KINDS=2d or 1d takes one kind only, LAB_FIRST=1 only the variants 0 of every dam, LAB_LAST=<file with dams> takes those after all others.
To change the code of a round that is running: hand_over.py keeps the old workers from taking another dam, and the new ones start with LAB_CLAIMS=<another folder>.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import time
import traceback
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
sys.path[:0] = [str(HERE), str(LAB / "cloud")]
os.environ.setdefault("OPENEAP_HMS", str(LAB / "dl/hms413/x/HEC-HMS-4.13"))
PACKS, RUNS, JOBS, CLAIMS = LAB / "bulk/packs", LAB / "runs", LAB / "jobs", LAB / os.environ.get("LAB_CLAIMS", "claims")
BENCH = JOBS / "bench"  # the workers see only what is under jobs/
FIRST = bool(os.environ.get("LAB_FIRST"))  # only the three floods with OpenEAP's own values, at every dam: what looks wrong there is a mistake of OpenEAP's
CELLS = 3000  # largest mesh, so that a run takes a minute or so on one core
OWN_CELLS = 4500  # and of the finer one along the river for the sunny-day flood, where most cells stay dry
COVER = "out/hec/ras/land_cover.json"  # where OpenEAP keeps the land cover it has looked up
BY_YEARS = HERE / "storm_by_years.txt"  # design_storm
LIMIT_S = int(os.environ.get("LAB_LIMIT_S", "900"))
STILL, EVERYWHERE = "once more with ground beside the stream that carries only the water above its rim", (-math.inf, math.inf)  # ras1d.build, calm
KEEP = os.environ.get("LAB_KEEP", "1") != "0"  # a small copy of every result, 1 MB in 1D and 5 in 2D, so that it can be measured again (kept.py)
VARIANTS = 4
OTHER_N = (1, 3)  # the 2D variants that have Manning's n the other way than the dam's own model: one value for the whole valley instead of the land cover's, or the land cover's instead of one value
PER_PASS = int(os.environ.get("LAB_PER_PASS", "5"))  # mistakes a dam gets in one pass


def seed(*x) -> int:
    return int(hashlib.sha256("/".join(map(str, x)).encode()).hexdigest()[:8], 16)


def stages(folder: Path):
    from openeap.pipeline import Run, stage_breach, stage_hydrology, stage_intake
    from openeap.project import Project

    r = Run(Project.load(folder / "project.yaml"), folder / "out", offline=True)
    for st in (stage_intake, stage_hydrology, stage_breach):
        st(r)
    return r


def patch_hms():
    """HEC-HMS on Linux starts only without the library path that older OpenEAP versions set."""
    from openeap.hec import hms_model

    if getattr(hms_model, "_lab", False):
        return
    real = hms_model.command

    def command(prog, script):
        args, env = real(prog, script)
        env.pop("LD_LIBRARY_PATH", None)
        return args, env
    hms_model.command, hms_model._lab = command, True


def settings(folder: Path, **ras) -> None:
    import yaml

    d = yaml.safe_load((folder / "project.yaml").read_text())
    own = d.setdefault("models", {}).setdefault("ras", {})
    for k, x in ras.items():
        own.pop(k, None) if x is None else own.update({k: x})
    (folder / "project.yaml").write_text(yaml.safe_dump(d, sort_keys=False))


def design_storm(folder: Path, key: str) -> None:
    """The dams in storm_by_years.txt get another hazard class and rule, so that their design flood comes from a storm by years. All the others have the PMF or half of it, and what is
    trained on those alone asks about every unaltered model with a 100-year storm."""
    import yaml

    for dam, hazard, rule in (x.split() for x in BY_YEARS.read_text().splitlines() if x and not x.startswith("#")):
        if dam == key:
            d = yaml.safe_load((folder / "project.yaml").read_text())
            d["dam"]["hazard_class"], d["hydrology"]["hazard_profile"] = hazard, rule
            (folder / "project.yaml").write_text(yaml.safe_dump(d, sort_keys=False))


class Bench:
    """One dam with one kind of model, ready to run variants of."""
    ROADS = "blocked"  # as OpenEAP suggests it

    def __init__(self, key: str, kind: str, worker: str, say=lambda s: None):
        import world

        self.key, self.kind, self.worker, self.heard = key, kind, worker, []

        def heard(x) -> None:
            self.heard.append(str(x)[:300])
            say(x)

        self.say = heard
        self.pack = world.Pack(PACKS / key)
        self.http = world.PackHttp(self.pack)
        self.home = BENCH / f"{key}_{kind}"
        self.out = RUNS / f"{key}_{kind}"
        self.out.mkdir(parents=True, exist_ok=True)
        patch_hms()
        import cloudras
        from openeap.hec import ras_settings

        ras_settings.SUNNY_CELLS = OWN_CELLS
        self.prog = cloudras.use(worker)
        self.scenes: dict[int, object] = {}
        self.ready()

    # ---- the unaltered model
    def ready(self) -> None:
        import world
        from openeap.hec import hms_model, ras_settings

        f = self.home
        if (f / "scene.pkl.gz").exists():
            with gzip.open(f / "scene.pkl.gz") as a, open(f / "scene.pkl", "wb") as b:
                shutil.copyfileobj(a, b)
            (f / "scene.pkl.gz").unlink()
        if not (f / "scene.pkl").exists():
            shutil.rmtree(f, ignore_errors=True)
            world.make_project(self.pack, f)
            settings(f, method=self.kind, terrain_ft=10, cores=1, roads=self.ROADS)
            design_storm(f, self.key)
            r = stages(f)
            self._cover(r)
            hms_model.run_model(r, self.say)
            r = stages(f)
            self._size(r)
            r = stages(f)
            self._scene(r)
        self.run = stages(f)
        if not (f / COVER).exists():
            self._cover(self.run)
            self.run = stages(f)
        self.sheet = ras_settings.ras(self.run)
        self.v = self.sheet.values()
        with open(f / "scene.pkl", "rb") as h:
            self.b = pickle.load(h)
        if self.kind == "2d":
            self._land(self.b, self.b.cover is not None)
        self.scenes[0] = self.b
        self._known()

    def pack_away(self) -> None:
        """Keep what it takes to go on with this dam later, in little room. The land cover stays: Manning's n comes from it."""
        for q in (self.home / COVER).parent.iterdir():
            if q.name != Path(COVER).name:
                shutil.rmtree(q) if q.is_dir() and not q.is_symlink() else q.unlink()
        with open(self.home / "scene.pkl", "rb") as a, gzip.open(self.home / "scene.pkl.gz", "wb", 3) as b:
            shutil.copyfileobj(a, b)
        (self.home / "scene.pkl").unlink()

    def _cover(self, r) -> None:
        """The land cover along the valley, which OpenEAP looks up while it is online."""
        from openeap.hec.ras_scene import Reach
        from openeap.research import sources

        sources.Http, r.offline = lambda *a, **k: self.http, False
        got, why = Reach.of(r).cover_classes
        r.offline = True
        if not got:
            raise RuntimeError(f"no land cover{why}")

    def _size(self, r) -> None:
        """A length of river that keeps the mesh small enough for the lab, and the design flood from shortly before the pool peaks."""
        from openeap.hec import ras_scene, ras_settings

        s = ras_settings.ras(r)
        reach = ras_scene.Reach.of(r)
        v = s.values()
        if self.kind == "2d":
            per_mile = ras_settings.mesh_sqft(reach, float(v["margin_ft"]), reach.length_mi) / reach.length_mi
            cell = float(np.clip(float(v["cell_ft"]), 60, 150))
            miles = float(np.clip(CELLS * cell**2 / max(per_mile, 1.0), 1.5, 6.0))
            miles = min(miles, float(v["length_mi"]))  # where OpenEAP ends the model: at the last lidar section, or at a large river
            settings(self.home, length_mi=round(miles, 2), cell_ft=cell)
        else:
            miles = min(float(os.environ.get("LAB_MILES", 6.0)), float(v["length_mi"]))
            settings(self.home, length_mi=round(miles, 2))
        if r.cache.get("sdf_routing") is not None and (hours := reach.hours("sdf", miles, reach.flood_start_hr(miles))) > 24.0:
            # shorter than in the product, but not so that the dam fails at the end of the run: below a dam in New York, whose lake takes in the whole storm, the breach began half an hour before it
            settings(self.home, sdf_hours=min(hours, max(24.0, float(np.ceil(hours - reach.travel_hr(miles) + 1.0)))))

    def _scene(self, r) -> None:
        """OpenEAP's own way to the final geometry: a first look at the largest flood, then the mesh or the sections that hold it."""
        from openeap.hec import ras1d, ras_model, ras_settings
        from openeap.hec.hms_model import HecError

        s = ras_settings.ras(r)
        v = s.values()
        say, out = self.say, ras_model.model_folder(r, self.kind)
        t0 = time.time()
        extra = {}
        if self.kind == "2d":
            b, plans, prj, _ = ras_model.write_model(r, say, "6.60", self.http, look=True)
            ras_model._terrain(self.prog, prj, say)
            for pl in plans:
                pl.cores = 1
            seen, storm = ras_model._first_look(s, plans, b, v, prj, self.prog, LIMIT_S, say)
            own, hours = ras_model._sunny_look(s, plans, b, v, prj, self.prog, LIMIT_S, say)
            ground = b.ground.z
            b, plans, prj, notes = ras_model.write_model(r, say, "6.60", self.http, seen=seen, sunny=own)
            if not np.array_equal(b.ground.z, ground, equal_nan=True):  # what is cut open below the breach follows the mesh
                ras_model._terrain(self.prog, prj, say)
            extra.update(seen=seen, own=own, hours=hours, storm=storm)
        else:
            try:
                water, more, tries, storm = ras_model._looks_1d(r, s, v, self.prog, self.http, LIMIT_S, say)
            except HecError as e:  # as OpenEAP does: no ground that begins to carry flow all at once
                if "unstable" not in str(e).lower() or not r.cache.get(ras1d.SWITCHES):
                    raise
                say(f"No first look came through: {STILL}")
                r.cache[ras1d.CALM] = True
                water, more, tries, storm = ras_model._looks_1d(r, s, v, self.prog, self.http, LIMIT_S, say)
                r.cache[ras1d.CALM], extra["calm"] = False, [EVERYWHERE]
            b, plans, prj, notes = ras_model.write_model(r, say, "6.60", self.http, water=water, more=more, calm=extra.get("calm", ()))
            b.tries = tries
            extra.update(water=water, more=more, storm=storm)
        b.notes = list(notes)  # write_model hands back the notes of the scene with its own
        b.look_s, b.extra = round(time.time() - t0, 1), extra
        bare(b)
        with open(self.home / "scene.pkl.new", "wb") as h:
            pickle.dump(b, h, protocol=5)
        if self.kind == "2d":
            shutil.rmtree(self.home / "Terrain_0", ignore_errors=True)
            shutil.copytree(out / "Terrain", self.home / "Terrain_0", ignore=shutil.ignore_patterns("ground_ft.tif"))
        shutil.rmtree(out, ignore_errors=True)
        os.replace(self.home / "scene.pkl.new", self.home / "scene.pkl")

    def _known(self) -> None:
        """What is known about the dam apart from the model: kept once for all of its runs."""
        from openeap.expert import context
        from openeap.hec import hms_model
        from openeap.hec.ras_scene import Reach, _storage
        from openeap.research import place

        f = self.out / "known.json"
        if f.exists() and '"side"' in f.read_text():
            return
        r, reach = self.run, Reach.of(self.run)
        hms, _ = hms_model.current(r)
        keep = {k: x["value"] for k, x in r.record.values.items() if not isinstance(x["value"], (list, tuple))}
        d = {"dam": self.key, "kind": self.kind, "nid": self.pack.nid, "line": place.known(r.evidence()), "project": r.project.dam.model_dump(mode="json"), "record": keep, "values": self.v,
             "suggested": {x.key: x.suggested for x in self.sheet.vars}, "datum": self.b.datum, "axis_fit": self.b.axis.fit, "river": context._river(r, reach, self.v), "low_ground": self.b.low_ground, "foot_ft": self.b.foot_ft, "breach_sta": self.b.breach_sta,
             "dam_from": self.b.dam_from, "dam_to": self.b.dam_to, "notes": self.b.notes, "storage": _storage(r, self.b.datum), "sections": reach.sections, "mean_flow": reach.mean_flow,
             "crossings": reach.crossings, "banks": [{"s": x.s, "sta": np.round(x.sta, 1), "z": np.round(x.z, 2), "sta_above": np.round(x.sta_above, 1), "z_above": np.round(x.z_above, 2)}
                                                       for x in getattr(self.b, "banks", [])], "side_streams": reach.side_streams, "look_s": self.b.look_s, "tries": getattr(self.b, "tries", None),
             "hms": {"peak_in": float(hms.inflow.max()), "peak_out": float(hms.outflow.max()), "peak_pool": float(hms.elev.max()), "t": np.round(hms.t_hr, 3).tolist(), "inflow": np.round(hms.inflow, 1).tolist(),
                     "outflow": np.round(hms.outflow, 1).tolist(), "elev": np.round(hms.elev, 2).tolist(), "side": {k: np.round(q, 1).tolist() for k, q in hms.side.items()}} if hms is not None else None}
        f.write_text(json.dumps(d, default=_plain))

    # ---- its geometry in other hands
    def scene(self, variant: int):
        """0 and 1: as OpenEAP makes it, with the roads blocked. 2: every road open. 3: a culvert or bridge under most of them, and other cells or section spacing.
        In 2D 1 and 3 have Manning's n the other way: one value for the whole valley where OpenEAP's own model takes it from the land cover (in the first 28 dams of the second round it was the
        other way round, to save time)."""
        other = self.kind == "2d" and variant in OTHER_N
        mapped = self.kind == "2d" and (self.b.cover is not None) != other
        if variant < 2 and not other:
            return self.b
        if variant not in self.scenes:
            rng = np.random.default_rng(seed(self.key, self.kind, "scene", variant))
            if variant == 1:
                how = {}
            elif variant == 2:
                how = {"roads": "open"}
            elif self.kind == "2d":
                how = {**self._structures(rng), "cell_ft": round(float(self.v["cell_ft"]) * float(rng.uniform(0.85, 1.5)) / 5) * 5.0}
            else:
                how = {**self._structures(rng), "xs_spacing_ft": round(float(self.v["xs_spacing_ft"]) * float(rng.uniform(0.7, 1.3)) / 10) * 10.0}
            b = self._built(how) if how else replace(self.b, sunny=self.b.sunny and replace(self.b.sunny))
            if self.kind == "2d":
                self._land(b, mapped)
            b.how = {**how, "n_by": "cover" if mapped else "one"} if self.kind == "2d" else how
            self.scenes[variant] = b
            if variant > 1:
                self.terrain(variant, b)
        return self.scenes[variant]

    def _land(self, b, mapped: bool = True) -> None:
        """Manning's n of a 2D model by land cover, or one value."""
        from shapely.geometry import Polygon

        from openeap.hec import ras_scene

        if mapped and b.cover is None:
            b.cover = ras_scene._cover(ras_scene.Reach.of(self.run), b.ground, b.river, Polygon(b.scene.perimeter), b.epsg, self.v, self.http, self.say, [])
        elif not mapped:
            b.cover = None
        if b.sunny is not None:
            b.sunny.cover = b.cover

    def _layer(self, b, pl, prj: Path) -> None:
        """The land cover as a layer of HEC-RAS's, and Manning's n of every cell face from it, as ras_model does it."""
        from openeap.hec import ras_cover, ras_model

        c, v = b.cover, self.v
        codes, table = ras_cover.below_dam(c.codes, c.x0, c.y1, c.step, c.table, b.river, float(v["toe_ft"]), float(v["near_dam_n"]), float(v["near_dam_ft"]))
        ras_cover.write_layer(prj.parent / ras_cover.FOLDER, codes, c.x0, c.y1, c.step, b.epsg, table)
        ras_model._faces_n(b, 1, pl, prj, self.prog, LIMIT_S, self.say)

    def _structures(self, rng) -> dict:
        """An answer for each road: mostly a culvert or bridge of the size OpenEAP suggests, some of it half closed by debris."""
        from openeap.hec import ras_scene, roads

        out: dict = {"roads": "each"}
        for r in roads.measured(self.run, ras_scene.Reach.of(self.run), self.v, self.http) or []:
            k = f"road_{r.key}"
            out[k] = ["structure", "structure", "structure", "blocked", "open"][int(rng.integers(5))]
            if out[k] == "structure":
                out[f"{k}_kind"] = (["bridge", "bridge", "box"] if r.real else ["box", "pipe", "bridge"])[int(rng.integers(3))]
                out[f"{k}_clogged_pct"] = [0.0, 0.0, 0.0, 50.0][int(rng.integers(4))]
        return out if len(out) > 1 else {"roads": "open"}

    def _built(self, how: dict, narrow: float = 0.0):
        """The geometry built once more with some values changed, the finer mesh of the sunny-day flood along with it. narrow: the 2D areas only this share as wide as they should be."""
        from shapely.geometry import LineString, Polygon

        from openeap.hec import ras1d, ras_scene, ras_settings, road_tables, roads, their_model

        f = self.home / "again"
        shutil.rmtree(f, ignore_errors=True)
        f.mkdir()
        for k in ("inputs", "research"):
            (f / k).symlink_to(self.home / k)
        shutil.copy(self.home / "project.yaml", f / "project.yaml")
        settings(f, **how)
        (f / COVER).parent.mkdir(parents=True)
        shutil.copy(self.home / COVER, f / COVER)
        if (at := (self.home / COVER).parent / their_model.FOLDER).exists():  # with FEMA's own model below the dam (confirmed.py)
            shutil.copytree(at, (f / COVER).parent / their_model.FOLDER)
        r = stages(f)
        s = ras_settings.ras(r)
        if roads.waiting(s):  # each road has its own questions once its bank is measured
            roads.measured(r, ras_scene.Reach.of(r), s.values(), self.http)
            s = ras_settings.ras(r)
        x = self.b.extra
        if self.kind == "1d":
            b = ras1d.build(r, s, self.http, water=x["water"], more=x["more"], swung=x.get("swung", ()), calm=x.get("calm", ()), weirs=x.get("weirs", ()))
            their_model.into(r, b, x["water"], calm=x.get("calm", ()))
            their_model.near_the_dam(r, b, s.values())
            b.tries = self.b.tries
        else:
            seen, own, line = x["seen"], x["own"], LineString(self.b.river)
            if own:
                own = (own[0], own[1] * float(how.get("cell_ft", self.v["cell_ft"])) / float(self.v["cell_ft"]), *own[2:])
            if narrow:
                slim = lambda sc: line.buffer(max(0.5 * narrow * Polygon(sc.perimeter).area / line.length, 1.5 * sc.cell_ft))  # noqa: E731
                seen, own = ras_scene.FirstLook(slim(self.b.scene)), own and (slim(self.b.sunny.scene), own[1], 0.0, own[3])
                s.var("margin_ft").value = 0.0
            b = bare(ras_scene.build(r, s, self.http, seen=seen, sunny=own))
            if b.sunny is not None:  # OpenEAP asks the larger floods' geometry for it. Here each flood is a project of its own
                b.sunny.cover = b.cover
        b.extra, b.values = x, s.values()
        if self.kind == "1d":
            plans = list(self.plans(b).values())
            road_tables.size(b.scene, plans)  # as ras_model.write_model does
            their_model.size(b.scene, plans, x["water"])
        shutil.rmtree(f, ignore_errors=True)
        return b

    def terrain(self, name, b) -> Path:
        """HEC-RAS's terrain of one geometry, made once."""
        from pyproj import CRS

        from openeap.hec import ras_run

        t = self.home / f"Terrain_{name}"
        if self.kind == "2d" and not (t / "Terrain.hdf").exists():
            shutil.rmtree(t, ignore_errors=True)
            t.mkdir()
            (t / "Projection.prj").write_text(CRS.from_epsg(b.epsg).to_wkt("WKT1_ESRI"))
            tif = b.ground.save(t / "ground_ft.tif")
            ras_run.make_terrain(self.prog, tif, t / "Projection.prj", t / "Terrain.hdf")
            tif.unlink()
        return t

    def plans(self, b) -> dict:
        from openeap.hec import hms_model, ras_model

        hms, why = hms_model.current(self.run)
        if hms is None:
            raise RuntimeError(why or "no HMS results")
        got, _ = ras_model.make_plans(self.run, getattr(b, "values", self.v), b, hms)
        for pl in got:
            pl.cores, pl.tables = 1, False
            pl.geometry = 1  # every run is a HEC-RAS project of its own here
            if more := self.b.extra.get("hours" if pl.sid == "sunny_day" else "storm"):  # what the first looks said
                ras_model.lengthen(pl, max(more, pl.hours))
            if self.kind == "1d" and getattr(self.b, "tries", None):
                pl.one = replace(pl.one, solver=self.b.tries[0][0])
                pl.interval = ras_model._interval(self.b.tries[0][1])
        return {pl.sid: pl for pl in got}

    # ---- one run
    def model(self, sid: str, variant: int):
        import faults as F

        b = deepcopy(self.scene(variant))
        pl = self.plans(b)[sid]
        how, b = getattr(b, "how", {}), b.of(sid)
        b.how = how
        d, off = self.run.project.dam, b.datum
        v = dict(self.v, peak_cfs=float(self.run.record.get(f"breach.{sid}.peak_outflow_cfs") or self.run.record.get("sdf.peak_outflow_cfs") or 0.0))
        return F.Model(self.kind, b, pl, v, d.crest + off, pl.breach.bottom_elev if pl.breach else d.streambed_elev_ft + off, self.routed, pool_at=lambda hours: self.pool_at(hours) + off)

    def routed(self, dt: float, n: int) -> np.ndarray:
        """What HEC-HMS lets out of the dam during the storm runs."""
        from openeap.hec import hms_model

        h, _ = hms_model.current(self.run)
        return np.interp(float(self.v["sdf_start_hr"]) + np.arange(n) * dt / 60.0, h.t_hr, h.outflow)

    def pool_at(self, hours: float) -> float:
        """The pool that HEC-HMS has so many hours into the storm runs, on the project's elevations."""
        from openeap.hec import hms_model

        h, _ = hms_model.current(self.run)
        return float(np.interp(float(self.v["sdf_start_hr"]) + hours, h.t_hr, h.elev))

    def case(self, name: str, keep: bool = False) -> dict:
        """name: <flood>.<variant>[.<mistake>], e.g. sunny_day.2.n_low. Runs it and writes runs/<dam>_<kind>/<name>.npz and .json."""
        import faults as F
        import kept
        if os.environ.get("LAB_LATE"):
            import late_faults  # noqa: F401  (adds its mistakes to F.FAULTS)
        from openeap.expert.case import read_ras
        from openeap.hec import ras1d, ras1d_run, ras_files, ras_model, ras_run, road_tables, their_model
        from openeap.hec.hms_model import HecError

        sid, var, *wrong = name.split(".")
        note = {"dam": self.key, "kind": self.kind, "case": name, "flood": sid, "variant": int(var), "fault": wrong[0] if wrong else None}
        t0, again = time.time(), False
        self.heard.clear()
        job = JOBS / f"{self.worker}_{self.key}_{self.kind}_{seed(name) % 10000}"
        shutil.rmtree(job, ignore_errors=True)
        try:
            m = self.model(sid, int(var))
            note["scene"] = getattr(m.b, "how", {})
            note["varied"] = F.vary(m, np.random.default_rng(seed(self.key, sid, var)), least=var == "0")
            if wrong and self.kind == "1d":  # computed the way that its sound twin needed
                self._like_twin(m, sid, var)
            if wrong:
                did = F.FAULTS[wrong[0]].do(m, np.random.default_rng(seed(self.key, name)))
                if did is None:
                    note["skipped"] = True
                    (self.out / f"{name}.json").write_text(json.dumps(note, default=_plain))
                    return note
                note["did"] = did
            if wrong and self._twin(sid, var, "hours"):  # its sound twin had to run longer
                ras_model.lengthen(m.pl, max(self._twin(sid, var, "hours"), m.pl.hours))
            b, own = (self._again(m), "x") if m.rebuild else (m.b, None if m.terrain is None else "x")
            for k, q in zip(b.scene.nodes if self.kind == "1d" else [], self._twin(sid, var, "tables") or [] if wrong else []):
                if q != k.most:
                    road_tables.resize(b.scene, k, q)
            if wrong and self.kind == "1d":  # and the tables of FEMA's bridges that it ended with, else a mistake is noticed by a table that nobody planted
                theirs = {k.rs: k for k in their_model.bridges(b.scene)}
                for rs, alone, size in self._twin(sid, var, "bridges") or []:
                    if rs in theirs:
                        theirs[rs].up.theirs = their_model.one_equation(theirs[rs].up.theirs) if alone else theirs[rs].up.theirs
                        theirs[rs].up.table = tuple(size) if size else None
            if m.terrain is not None:
                b.ground.z = m.terrain(b.ground.z)
            job.mkdir(parents=True)
            mapped = self.kind == "2d" and b.cover is not None
            prj = ras_files.write(b.scene, [m.pl], job, "6.60", cover=mapped)
            if m.text is not None:
                m.text(job)
            self._road_tables(prj)
            if self.kind == "2d":
                if own:
                    shutil.rmtree(self.home / "Terrain_x", ignore_errors=True)
                t = self.terrain(own or (int(var) if int(var) > 1 else 0), b)
                (job / "Terrain").mkdir()
                for q in t.iterdir():
                    os.link(q, job / "Terrain" / q.name)
            if mapped:
                self._layer(b, m.pl, prj)
            note["built_s"] = round(time.time() - t0, 1)
            t1, hdf = time.time(), prj.with_suffix(".p01.hdf")
            ways, swung = [tuple(x) for x in self.b.tries] if self.kind == "1d" and not wrong else [], []
            closest = float(self.v["xs_closest_ft"]) if ways and var == "0" and len(self.b.extra.get("swung", ())) < ras1d_run.CLOSER else 0.0
            still = bool(ways) and var == "0" and not self.b.extra.get("calm")
            weirs = set(self.b.extra.get("weirs", ()))
            if weirs:  # no other solver only to keep them
                ways = [x for x in ways if x[0] == ways[0][0]]

            def go(longer: bool = False) -> None:
                try:
                    if ways:  # as OpenEAP does: with more time for a river that has not settled, larger tables for a road, another way of computing
                        ras1d_run.compute(self.prog, prj, 1, m.pl, b, ways, LIMIT_S, self.say, longer=longer, closest_ft=closest, still=still,
                                          weirs=bool(ways) and var == "0" and not self.b.extra.get("decks"))
                    else:
                        ras_run.compute(self.prog, prj, 1, LIMIT_S, self.say)
                    note["ok"] = True
                except HecError as e:
                    note["ok"], note["error"] = False, str(e)[:3000]
                except (ras1d_run.Swings, ras1d_run.Held) as e:
                    note["ok"] = False
                    swung.append(e)

            go(longer=True)
            while note["ok"] and not wrong and self._goes_on(b, m.pl, hdf):  # as OpenEAP does: until the flood is through
                ras_model.lengthen(m.pl, min(2 * m.pl.hours, ras_model.LONGEST_HR))
                note["hours"] = m.pl.hours
                ras_files.write_plan(b.scene, m.pl, 1, prj, "6.60", flows=True)
                go()
            if note["ok"] and m.pl.breach and note["fault"] != "breach_never":
                if read_ras(hdf).dam.get("bottom_width_ft") is None:  # as OpenEAP does: the breach starts where HEC-RAS's own water at the dam peaks
                    old, m.pl.breach.trigger_elev = m.pl.breach.trigger_elev, round(self._finished(b, m.pl, hdf).highest - 0.05, 2)
                    note["trigger_down_ft"] = round(old - m.pl.breach.trigger_elev, 2)
                    ras_files.write_plan(b.scene, m.pl, 1, prj, "6.60")
                    go()
            if ways:
                note.update(way=list(ways[0]), settles_hr=m.pl.one.warmup_hr, tables=[k.most for k in b.scene.nodes],
                            bridges=[[k.rs, k.up.theirs.alone, k.up.table] for k in their_model.bridges(b.scene)])
            note["ran_s"] = round(time.time() - t1, 1)
            if note["ok"] and not wrong:
                self._road_tables(prj, keep=True)
            lost = bool(weirs) and var == "0" and not wrong and not swung and (not note["ok"] or any(k > 1.0 for k, _ in ras1d_run.errors(self._finished(b, m.pl, hdf), b.scene)))
            stuck = bool(ways) and var == "0" and not wrong and not note["ok"] and "unstable" in note.get("error", "").lower() and "calm" not in self.b.extra and any(ras1d.switching(x) for x in b.scene.valley)
            again = self._closer(sid, swung[0]) if swung else self._decks(sid) if lost else self._stays(sid) if stuck else bool(note["ok"]) and self.kind == "2d" and var == "0" and not wrong and self._wider(sid, hdf, b)
            if hdf.exists() and not again:
                try:
                    c, names = kept.measured(hdf)
                    c.save(self.out / f"{name}.tmp.npz")
                    os.replace(self.out / f"{name}.tmp.npz", self.out / f"{name}.npz")
                    note["gaps"] = c.gaps
                    everywhere(hdf, self.out / "all" / name)
                    if KEEP:
                        kept.keep(hdf, self.out / "kept" / f"{name}.zip", names)
                except OSError as e:
                    note["unread"] = str(e)[:300]
        except Exception as e:  # noqa: BLE001 - the lab goes on with the next one
            note["ok"], note["lab_error"], note["trace"] = False, f"{type(e).__name__}: {e}"[:600], traceback.format_exc().splitlines()[-6:]
        finally:
            if not keep:
                shutil.rmtree(job, ignore_errors=True)
        if again:
            return self.case(name, keep)
        note["s"] = round(time.time() - t0, 1)
        note["said"] = [x for x in self.heard if "still computing" not in x][:20]  # what had to be run again, and why
        (self.out / f"{name}.json").write_text(json.dumps(note, default=_plain))
        return note

    def _road_tables(self, prj: Path, keep: bool = False) -> None:
        """HEC-RAS works out its tables for every geometry file that is new to it, up to 4 minutes with several closed roads. Runs of a dam with the same geometry, letter by letter, get them from the
        first one, as in a project folder with several plans. The highest water and all flows stay the same to the last digit."""
        from openeap.hec import kept_tables

        files = kept_tables.files(prj, 1)
        at = self.home / "tables" / kept_tables.mark(prj)
        if self.kind != "1d" or (at / files[1].name).exists() == keep:
            return
        at.mkdir(parents=True, exist_ok=True)
        for f in files:  # with their times: HEC-RAS goes by that of the text file
            shutil.copy2(*((f, at / f.name) if keep else (at / f.name, f)))

    def _wider(self, sid: str, hdf: Path, b) -> bool:
        """As OpenEAP does when a flood has reached the edge of its mesh: the mesh laid out once more around where that flood stood. The other runs on the old mesh are made again too."""
        from openeap.hec import ras_model, ras_read

        old, x, r = self.b, self.b.extra, ras_read.read(hdf, sid)
        own = sid == "sunny_day" and old.sunny is not None
        n, tries = len(ras_read.short_of_room(r, b.scene, b.ground)), x.setdefault("wider", {})
        if n <= ras_model.AT_EDGE or tries.get(own, 0) >= ras_model.MORE_ROOM:
            return False
        self.say(f"The {sid} flood reaches the edge of its mesh in {n} cells: a wider one")
        tries[own] = tries.get(own, 0) + 1
        if own:
            x["own"] = ras_model.wider_own(r, b, x["own"])
        else:
            x["seen"] = ras_model.stood(r, b)
        new = self._built({})
        new.notes, new.look_s = old.notes + [q for q in new.notes if q not in old.notes], old.look_s
        same = {}
        for f in (self.out / "all").glob("*.0.npz"):
            z = np.load(f)
            k = f.name.split(".")[0]
            same[k] = ras_model.same_mesh(old.of(k), new.of(k), (z["xy"] + z["corner"])[np.nanmax(np.atleast_2d(z["top"])[:1], axis=0) > z["bed"] + 0.1])
        for f in self.out.rglob("*.*.*"):  # sunny_day.0.json, all/sdf.1.npz, kept/sdf.2.n_low.zip, ...
            if not same.get(f.name.split(".")[0], False):
                f.unlink()
        for t in self.home.glob("Terrain_*"):
            shutil.rmtree(t, ignore_errors=True)
        self.b, self.scenes = new, {0: new}
        with open(self.home / "scene.pkl.new", "wb") as h:
            pickle.dump(new, h, protocol=5)
        os.replace(self.home / "scene.pkl.new", self.home / "scene.pkl")
        return True

    def _closer(self, sid: str, e) -> bool:
        """As OpenEAP does when the flow swings between two cross sections (e: ras1d_run.Swings): more of them there, or no flow in the ground beside the stream that switches on and off. And where HEC-RAS holds
        too much water above blocked roads (ras1d_run.Held): weirs across the river. The runs with the old model are made again."""
        from openeap.hec import ras1d_run

        old = self.b
        if isinstance(e, ras1d_run.Held):
            self.say(f"The {sid} flood stands too high above {e}: a weir across the river there")
            old.extra["weirs"] = {*old.extra.get("weirs", ()), *(k.way.road.key for k, _ in e.roads)}
            return self._anew()
        for places, name, cure in ((e.rims, "calm", "ground beside the stream stays still there"), ([e.where] if e.where else [], "swung", "cross sections closer together there")):
            for lo, hi in places:
                self.say(f"The {sid} flood swings {max(lo, 0.0) / 5280:.1f} to {hi / 5280:.1f} miles below the dam: {cure}")
            if places:
                old.extra.setdefault(name, []).extend(places)
        return self._anew()

    def _stays(self, sid: str) -> bool:
        """As OpenEAP does when HEC-RAS loses the flood with every way of computing."""
        self.say(f"HEC-RAS does not get through the {sid} flood: {STILL}")
        self.b.extra["calm"] = [EVERYWHERE]
        return self._anew()

    def _decks(self, sid: str) -> bool:
        """As OpenEAP does when HEC-RAS does not get through with weirs across the river: closed bridges again."""
        self.say(f"HEC-RAS does not get through the {sid} flood with roads as weirs: closed bridges again")
        self.b.extra.update(weirs=set(), decks=True)
        return self._anew()

    def _anew(self) -> bool:
        """The model once more with what its runs have shown. All cases so far are made again."""
        old, new = self.b, self._built({})
        new.notes, new.look_s = old.notes + [q for q in new.notes if q not in old.notes], old.look_s
        for f in self.out.rglob("*.*.*"):
            f.unlink()
        self.b, self.scenes = new, {0: new}
        with open(self.home / "scene.pkl.new", "wb") as h:
            pickle.dump(new, h, protocol=5)
        os.replace(self.home / "scene.pkl.new", self.home / "scene.pkl")
        return True

    def _like_twin(self, m, sid: str, var: str) -> None:
        """The solver, the interval and the hours to settle that the unaltered model came to."""
        from openeap.hec import ras_model

        way, hours = self._twin(sid, var, "way"), self._twin(sid, var, "settles_hr")
        if way:
            m.pl.one, m.pl.interval = replace(m.pl.one, solver=way[0]), ras_model._interval(way[1])
        if hours and m.pl.one.warmup_hr:
            m.pl.one = replace(m.pl.one, warmup_hr=hours)

    def _finished(self, b, pl, hdf: Path):
        """A finished run as OpenEAP reads it."""
        from openeap.hec import ras1d_run, ras_read

        return ras_read.read(hdf, pl.sid) if self.kind == "2d" else ras1d_run.read(hdf, pl.sid, b.scene, pl.breach.trigger_elev if pl.breach else None)

    def _goes_on(self, b, pl, hdf: Path) -> bool:
        from openeap.hec import ras_model

        return ras_model.goes_on(pl, self._finished(b, pl, hdf))

    def _twin(self, sid: str, var: str, key: str):
        """What the unaltered model needed (hours for the river to settle, length of the run), for its twins with a mistake."""
        f = self.out / f"{sid}.{var}.json"
        return json.loads(f.read_text()).get(key) if f.exists() else None

    def _again(self, m):
        """The geometry of a mistake that changes the mesh itself, under the plan already made."""
        how = {**getattr(m.b, "how", {}), **{k: x for k, x in m.rebuild.items() if k not in ("narrow", "cells")}}
        if "cells" in m.rebuild:
            how["cell_ft"] = round(float(how.get("cell_ft", self.v["cell_ft"])) * m.rebuild["cells"] / 10) * 10.0
        b = self._built({k: x for k, x in how.items() if k != "n_by"}, m.rebuild.get("narrow", 0.0)).of(m.pl.sid)
        b.cover = m.b.cover
        for k in ("manning", "outlet_slope", "dam_coef", "elev_volume"):
            setattr(b.scene, k, getattr(m.sc, k))
        br = m.pl.breach
        if br is not None:  # the same breach on the new dam line
            half = br.bottom_width_ft / 2 + br.left_slope * (m.crest - br.bottom_elev)
            lo, hi = b.dam_from + half, b.dam_to - half
            br.center_sta = round(float(np.clip(b.breach_sta, lo, hi)) if lo <= hi else (b.dam_from + b.dam_to) / 2, 1)
            br.bottom_elev = round(max(br.bottom_elev, b.low_ground + 0.1), 2)
        still = (60, np.zeros(int(np.ceil(m.pl.hours)) + 1))
        m.pl.side_inflows = {i.name: m.pl.side_inflows.get(i.name, still) for i in b.scene.inflows}
        return b

    def cases(self, passes: int = 1) -> list[str]:
        """The dam's list. First the three floods with OpenEAP's own values. Then with every pass the unaltered runs of one more variant and PER_PASS mistakes, each in a variant whose sound
        run is there, so that every mistake has its twin."""
        import faults as F

        floods = [k for k in ("sunny_day", "sdf") if k in self.plans(self.b)]
        if not floods:  # OpenEAP gives this dam no breach (masonry, concrete): nothing to learn here
            return []
        rng = np.random.default_rng(seed(self.key, self.kind, "list"))
        order = [0, *(1 + rng.permutation(VARIANTS - 1)).tolist()]
        names = [k for k, f in F.FAULTS.items() if self.kind in f.kinds]
        names = [names[i] for i in rng.permutation(len(names))]
        sound = lambda i: [f"{s}.{i}" for s in (*floods, *(["sdf_no_breach"] if i in (0, 2) else []))]  # noqa: E731
        out, j = sound(0), 0
        for n in range(1, passes + 1):
            if n < VARIANTS:
                out += sound(order[n])
            for k in names[j:j + PER_PASS]:
                i = order[int(rng.integers(min(n + 1, VARIANTS)))]
                here = [s for s in (*floods, *floods, "sdf_no_breach") if s in F.FAULTS[k].runs]
                if here:
                    s = here[int(rng.integers(len(here)))]
                    out.append(f"{s}.{i if s != 'sdf_no_breach' or i in (0, 2) else 0}.{k}")
            j += PER_PASS
        return out


def bare(b):
    """Without what only OpenEAP's own run needs and what no file can keep."""
    for x in (b, b.sunny):
        if x is not None:
            x.site = None
    return b


def everywhere(hdf: Path, to: Path) -> None:
    """The highest water in every cell and the fastest at every face, or in every cross section: for looking at more than the Case keeps."""
    import h5py

    from openeap.expert.case import BASE

    keep = {}
    with h5py.File(hdf, "r") as f:
        for area in f.get("Geometry/2D Flow Areas", {}):
            g, r = f"Geometry/2D Flow Areas/{area}", f"{BASE}/Summary Output/2D Flow Areas/{area}"
            if f"{g}/Cells Center Coordinate" not in f or r not in f:
                continue
            xy = f[f"{g}/Cells Center Coordinate"][()]
            keep.update(corner=xy.min(axis=0), xy=(xy - xy.min(axis=0)).astype("float32"), bed=f[f"{g}/Cells Minimum Elevation"][()].astype("float32"),
                        faces=f[f"{g}/Faces Cell Indexes"][()].astype("int32"), sill=f[f"{g}/Faces Minimum Elevation"][()].astype("float32"))
            for k, name in (("top", "Maximum Water Surface"), ("speed", "Maximum Face Velocity"), ("error", "Cell Maximum Water Surface Error")):
                if f"{r}/{name}" in f:
                    keep[k] = f[f"{r}/{name}"][()].astype("float32")
        x = f.get(f"{BASE}/Summary Output/Cross Sections")
        if x is not None:
            keep.update({f"xs/{k}": v[()].astype("float32") for k, v in x.items() if hasattr(v, "dtype") and v.dtype.kind == "f"})
    if keep:
        to.parent.mkdir(exist_ok=True)
        with open(f"{to}.tmp", "wb") as h:
            np.savez_compressed(h, **keep)
        os.replace(f"{to}.tmp", f"{to}.npz")


def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def dams() -> list[str]:
    """The dams in a fixed random order; those that the lidar does not show clearly, and those that are no embankments, are left out. LAB_LAST: a file with the dams that come after all the
    others, in its order. LAB_ONLY: no other dams than these, LAB_NOT: not these (when a round goes on with newer code, the dams begun with the older one)."""
    last = {k: i for i, k in enumerate(Path(os.environ["LAB_LAST"]).read_text().split())} if os.environ.get("LAB_LAST") else {}
    skip = set((LAB / "leave_out.txt").read_text().split()) if (LAB / "leave_out.txt").exists() else set()
    skip |= set(os.environ.get("LAB_NOT", "").split())
    only = set(os.environ.get("LAB_ONLY", "").split())
    keys = sorted(p.name for p in PACKS.iterdir() if (p / "terrain.npz").exists() and p.name not in skip and (not only or p.name in only))
    return sorted(keys, key=lambda k: (last.get(k, -1), seed("order", k)))


HELD: dict[str, object] = {}


def claim(what: str) -> bool:
    """One worker per dam. The lock goes away with the process that holds it."""
    f = open(CLAIMS / what, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return False
    HELD[what] = f
    return True


def release(what: str) -> None:
    HELD.pop(what).close()


def work(worker: str, minutes: float, passes: int = 1) -> None:
    """Take dams until the time is up."""
    end = time.time() + minutes * 60
    CLAIMS.mkdir(parents=True, exist_ok=True)
    for key, kind in [(k, kind) for k in dams() for kind in os.environ.get("LAB_KINDS", "2d,1d").split(",")]:
        if time.time() > end:
            return
        done = RUNS / f"{key}_{kind}" / "done.json"
        if FIRST and (done.exists() or done.with_name("first.json").exists()):
            continue
        if done.exists():
            d = json.loads(done.read_text())
            if not d["built"] or d.get("passes", 1) >= passes:
                continue
        if not claim(f"{key}_{kind}"):
            continue
        try:
            if not (FIRST and done.with_name("first.json").exists()) and (not done.exists() or json.loads(done.read_text())["built"]):  # another worker may have ended it since the look above
                dam(key, kind, worker, end, passes)
        finally:
            release(f"{key}_{kind}")


def dam(key: str, kind: str, worker: str, end: float, passes: int) -> None:
    out = RUNS / f"{key}_{kind}"
    out.mkdir(parents=True, exist_ok=True)
    said: list[str] = []
    t0 = time.time()
    try:
        x = Bench(key, kind, worker, said.append)
        names = [n for n in x.cases(passes) if n.endswith(".0") or not FIRST]
    except Exception as e:  # noqa: BLE001
        (out / "done.json").write_text(json.dumps({"dam": key, "kind": kind, "built": False, "error": f"{type(e).__name__}: {e}"[:1500], "trace": traceback.format_exc().splitlines()[-8:], "said": said[-8:], "s": round(time.time() - t0, 1)}))
        shutil.rmtree(BENCH / f"{key}_{kind}", ignore_errors=True)
        print(time.strftime("%H:%M:%S"), worker, key, kind, "NOT BUILT", str(e)[:200].replace("\n", " "), flush=True)
        return
    print(time.strftime("%H:%M:%S"), worker, key, kind, f"built in {time.time() - t0:.0f} s, {len(x.b.scene.cells)} cells", flush=True)
    n = bad = 0
    while todo := [q for q in names if not (out / f"{q}.json").exists()]:  # a mesh laid out again takes finished runs back
        if time.time() > end:
            return
        name = todo[0]
        r = x.case(name)
        n += 1
        bad += not r.get("ok") and not r.get("skipped")
        print(time.strftime("%H:%M:%S"), worker, key, kind, name, "ok" if r.get("ok") else ("skipped" if r.get("skipped") else "FAILED " + str(r.get("lab_error") or r.get("error"))[:140].replace("\n", " ")), r.get("ran_s"), "s", flush=True)
    (out / ("first.json" if FIRST else "done.json")).write_text(json.dumps({"dam": key, "kind": kind, "built": True, "passes": passes, "runs": n, "failed": bad, "s": round(time.time() - t0, 1)}))
    for q in ("Terrain_2", "Terrain_3", "Terrain_x"):
        shutil.rmtree(BENCH / f"{key}_{kind}" / q, ignore_errors=True)
    if FIRST:
        shutil.rmtree(BENCH / f"{key}_{kind}" / "Terrain_0", ignore_errors=True)  # made again in seconds
        x.pack_away()


def state() -> None:
    import collections

    c, secs, wrong = collections.Counter(), collections.defaultdict(list), collections.Counter()
    for p in RUNS.glob("*/*.json"):
        if p.name == "known.json":
            continue
        d = json.loads(p.read_text())
        if p.name in ("first.json", "done.json"):
            c["dams done" if d["built"] else "dams not built"] += 1
            if not d["built"]:
                wrong["NOT BUILT " + d["error"][:110].replace("\n", " ")] += 1
            continue
        c[("skipped" if d.get("skipped") else "ok" if d.get("ok") else "lab error" if d.get("lab_error") else "HEC failed") + (" sound " if not d["fault"] else " mistake ") + d["kind"]] += 1
        if d.get("ran_s"):
            secs[d["kind"]].append(d["ran_s"])
        if d.get("lab_error"):
            wrong[d["lab_error"][:120]] += 1
        elif not d.get("ok") and not d.get("skipped") and not d["fault"]:
            wrong["SOUND FAILED " + d["error"][:110].replace("\n", " ")] += 1
    print(dict(sorted(c.items())), {k: round(float(np.median(v)), 1) for k, v in secs.items()})
    for k, n in wrong.most_common(14):
        print(n, k)


if __name__ == "__main__":
    if sys.argv[1] == "work":
        work(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    elif sys.argv[1] == "one":
        x = Bench(sys.argv[2], sys.argv[3], sys.argv[4], print)
        for name in sys.argv[5:] or x.cases():
            print(json.dumps(x.case(name, keep=True), default=_plain)[:900], flush=True)
    else:
        state()
