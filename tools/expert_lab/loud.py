"""Break an unaltered model so that HEC-RAS refuses it or stops, and keep word for word what HEC-RAS says. The messages teach messages.py.

    python loud.py <worker> 2d|1d [case ...]        needs <lab>/jobs/loud_2d and loud_1d: the files of one unaltered run of each kind

Each case changes the model's text files the way a person, an editor or another program would.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LAB = Path(os.environ.get("OPENEAP_LAB", "/home/user/lab"))
LIMIT_S = 150
CASES: dict[str, tuple[tuple[str, ...], object]] = {}


def case(name: str, *kinds: str):
    def add(f):
        CASES[name] = (kinds or ("2d", "1d"), f)
        return f
    return add


class Files:
    """The model's text files, with plain line ends while they are edited."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.t = {k: (folder / f"openeap.{k}").read_text("cp1252").replace("\r\n", "\n") for k in ("g01", "u01", "p01", "prj", "rasmap") if (folder / f"openeap.{k}").exists()}
        self.end = "\r\n"

    def put(self) -> None:
        for k, t in self.t.items():
            (self.folder / f"openeap.{k}").write_bytes(t.replace("\n", self.end).encode("cp1252"))
        for f in self.folder.glob("openeap.*"):
            if f.suffix in (".hdf", ".o01", ".dss", ".bco01", ".x01", ".b01", ".c01", ".r01", ".O01") and "Terrain" not in f.name:
                f.unlink()

    def sub(self, k: str, pat: str, new, n: int = 1) -> None:
        self.t[k], did = re.subn(pat, new, self.t[k], count=n, flags=re.M)
        if not did:
            raise ValueError(f"{pat} is not in the .{k} file")

    def line(self, k: str, key: str, value: str) -> None:
        self.sub(k, rf"^{re.escape(key)}=.*$", f"{key}={value}")

    def drop(self, k: str, start: str, lines: int = 1) -> None:
        self.sub(k, rf"^{start}.*\n" + r"(?:.*\n)" * (lines - 1), "")

    # numbers in columns of 8 or 16
    def table(self, k: str, head: str, change, width: int = 8, per: int = 10, both: int = 2, at: int = 0) -> None:
        """Change the numbers under a `head= n` line: change(list) -> list. both: numbers per entry."""
        rows = self.t[k].split("\n")
        here = [i for i, r in enumerate(rows) if r.startswith(head)][at]
        n = int(re.findall(r"\d+", rows[here].split("=")[1])[0]) * both
        i, v = here + 1, []
        while len(v) < n:
            v += [float(rows[i][j:j + width]) for j in range(0, len(rows[i].rstrip()), width)]
            i += 1
        v = change(v[:n])
        body = ["".join(f"{x:{width}.{max(0, 2 if width == 8 else 7)}f}"[:width].rjust(width) for x in v[j:j + per]) for j in range(0, len(v), per)]
        rows[here] = re.sub(r"=\s*\d+", f"= {len(v) // both}", rows[here], count=1)
        self.t[k] = "\n".join(rows[:here + 1] + body + rows[i:])


# ------------------------------------------------------------------ both kinds

@case("date_backwards")
def _(f):
    f.sub("p01", r"^Simulation Date=(\w+,\d+),(\w+,\d+)", r"Simulation Date=02JAN2030,0000,01JAN2030,0000")


@case("units_si")
def _(f):
    f.sub("prj", r"^English Units$", "SI Units")


@case("window_long")
def _(f):
    f.sub("p01", r"^Simulation Date=(\w+),(\d+),(\w+),(\d+)", r"Simulation Date=\1,\2,06JAN2030,\4")


@case("output_finer_than_step")
def _(f):
    f.line("p01", "Computation Interval", "10MIN")
    f.line("p01", "Output Interval", "1MIN")
    f.t["p01"] = f.t["p01"].replace("Computation Time Step Use Courant=-1", "Computation Time Step Use Courant=0")


@case("step_uneven")
def _(f):
    f.line("p01", "Computation Interval", "7SEC")


@case("no_outlet")
def _(f):
    f.drop("u01", "Friction Slope=")


@case("outlet_slope_zero")
def _(f):
    f.sub("u01", r"^Friction Slope=.*$", "Friction Slope=0,0")


@case("no_initial_pool")
def _(f):
    f.drop("u01", "Initial Storage Elev=")


@case("pool_above_curve")
def _(f):
    f.sub("u01", r"^(Initial Storage Elev=[^,]*),.*$", r"\1,1200")


@case("pool_below_curve")
def _(f):
    f.sub("u01", r"^(Initial Storage Elev=[^,]*),.*$", r"\1,700")


@case("curve_goes_down")
def _(f):
    def down(v):
        v[len(v) // 2 // 2 * 2 + 1] = v[1]
        return v
    f.table("g01", "Storage Area Vol Elev=", down)


@case("curve_one_point")
def _(f):
    f.table("g01", "Storage Area Vol Elev=", lambda v: v[:2])


@case("no_geometry_file")
def _(f):
    f.t.pop("g01")
    (f.folder / "openeap.g01").unlink()


@case("no_flow_file")
def _(f):
    f.t.pop("u01")
    (f.folder / "openeap.u01").unlink()


@case("unix_line_ends")
def _(f):
    f.end = "\n"


@case("no_inflow")
def _(f):
    f.sub("u01", r"^Lateral Inflow Hydrograph=.*\n(?:[ \d.\-]+\n)+", "")


@case("inflow_short")
def _(f):
    f.table("u01", "Lateral Inflow Hydrograph=", lambda v: v[:2], both=1)


@case("breach_bottom_above_start")
def _(f):
    f.sub("p01", r"^(Breach Geom=[\d.]+,[\d.]+),[\d.]+,(.*)$", r"\1,960,\2")


@case("breach_below_ground")
def _(f):
    f.sub("p01", r"^(Breach Geom=[\d.]+,[\d.]+),[\d.]+,(.*)$", r"\1,850,\2")


@case("breach_beside_dam")
def _(f):
    f.sub("p01", r"^Breach Geom=[\d.]+,", "Breach Geom=9000,")


@case("breach_time_zero")
def _(f):
    f.sub("p01", r"^(Breach Geom=(?:[^,]*,){8})[\d.]+,", r"\g<1>0,")


@case("breach_wider_than_dam")
def _(f):
    f.sub("p01", r"^(Breach Geom=[\d.]+),[\d.]+,", r"\1,6000,")


@case("text_in_number")
def _(f):
    f.sub("u01", r"^(Friction Slope=).*$", r"\1abc,0")


@case("letters_in_geometry")
def _(f):
    """A table of the geometry edited by hand, or cut by a program that did not know its columns."""
    f.sub("g01", r"^(Storage Area Vol Elev=.*\n.{8}).{8}", r"\g<1>  12x4,5")


@case("geometry_cut_short")
def _(f):
    f.t["g01"] = f.t["g01"][:len(f.t["g01"]) // 3]


# ------------------------------------------------------------------ 2D

@case("no_terrain", "2d")
def _(f):
    shutil.rmtree(f.folder / "Terrain")


@case("terrain_cut", "2d")
def _(f):
    """The mesh moved so far that part of it lies past the terrain."""
    def move(v):
        return [x + 6000 if i % 2 == 0 else x for i, x in enumerate(v)]
    f.table("g01", "Storage Area Surface Line=", move, width=16, per=2)
    f.table("g01", "Storage Area 2D Points=", move, width=16, per=4)


@case("cell_many_sides", "2d")
def _(f):
    import math

    def ring(v):
        cx, cy = v[len(v) // 4 * 2], v[len(v) // 4 * 2 + 1]
        keep = [q for i in range(0, len(v), 2) if math.hypot(v[i] - cx, v[i + 1] - cy) > 260 for q in (v[i], v[i + 1])]
        return keep + [cx, cy] + [q for k in range(12) for q in (cx + 220 * math.cos(k * math.pi / 6), cy + 220 * math.sin(k * math.pi / 6))]
    f.table("g01", "Storage Area 2D Points=", ring, width=16, per=4)


@case("points_too_close", "2d")
def _(f):
    f.table("g01", "Storage Area 2D Points=", lambda v: v + [v[100] + 0.01, v[101]], width=16, per=4)


@case("points_outside", "2d")
def _(f):
    f.table("g01", "Storage Area 2D Points=", lambda v: v + [v[0] + 90000, v[1]], width=16, per=4)


@case("no_points", "2d")
def _(f):
    f.table("g01", "Storage Area 2D Points=", lambda v: v[:2], width=16, per=4)


@case("weir_below_ground", "2d")
def _(f):
    f.table("g01", "Conn Weir SE=", lambda v: [x - 40 if i % 2 else x for i, x in enumerate(v)])


@case("weir_short", "2d")
def _(f):
    f.table("g01", "Conn Weir SE=", lambda v: [x * 0.2 if i % 2 == 0 else x for i, x in enumerate(v)])


@case("connection_to_nowhere", "2d")
def _(f):
    f.sub("g01", r"^Connection Dn SA=.*$", "Connection Dn SA=Nowhere         ")


@case("outlet_line_inside", "2d")
def _(f):
    f.table("g01", "BC Line Arc=", lambda v: [x - 2500 if i % 2 == 0 else x + 900 for i, x in enumerate(v)], width=16, per=4)


@case("no_n", "2d")
def _(f):
    f.sub("g01", r"^Storage Area Mannings=.*$", "Storage Area Mannings=")


@case("em_solver_long_step", "2d")
def _(f):
    f.sub("p01", r"^UNET D2 Equation=.*$", "UNET D2 Equation= 2 ", 9)
    f.line("p01", "Computation Interval", "5MIN")
    f.line("p01", "Computation Time Step Use Courant", "0")


@case("em_solver_old_turbulence", "2d")
def _(f):
    f.sub("p01", r"^UNET D2 Equation=.*$", "UNET D2 Equation= 2 ", 9)
    f.sub("p01", r"^UNET D2 Turbulence Formulation=.*$", "UNET D2 Turbulence Formulation=Non-Conservative (original)", 9)
    f.sub("p01", r"^UNET D2 Eddy Viscosity=.*$", "UNET D2 Eddy Viscosity=0.3,0.1", 9)


@case("elm_long_step", "2d")
def _(f):
    f.line("p01", "Computation Interval", "10MIN")
    f.line("p01", "Output Interval", "10MIN")
    f.line("p01", "Mapping Interval", "10MIN")
    f.line("p01", "Instantaneous Interval", "10MIN")
    f.line("p01", "Computation Time Step Use Courant", "0")


@case("two_names_alike", "2d")
def _(f):
    f.sub("g01", r"^BC Line Name=Side 1 .*$", "BC Line Name=Outlet                          ")


# ------------------------------------------------------------------ 1D

def section(f: Files, change, at: int = 12) -> None:
    f.table("g01", "#Sta/Elev=", change, at=at)


@case("stations_mixed", "1d")
def _(f):
    def mix(v):
        v[10], v[14] = v[14], v[10]
        return v
    section(f, mix)


@case("bank_not_on_point", "1d")
def _(f):
    rows = [m for m in re.finditer(r"^Bank Sta=([\d.]+),([\d.]+)", f.t["g01"], re.M)][12]
    f.t["g01"] = f.t["g01"][:rows.start()] + f"Bank Sta={float(rows.group(1)) + 1.37:g},{rows.group(2)}" + f.t["g01"][rows.end():]


@case("bank_outside", "1d")
def _(f):
    rows = [m for m in re.finditer(r"^Bank Sta=([\d.]+),([\d.]+)", f.t["g01"], re.M)][12]
    f.t["g01"] = f.t["g01"][:rows.start()] + f"Bank Sta={rows.group(1)},99999" + f.t["g01"][rows.end():]


@case("section_600_points", "1d")
def _(f):
    def many(v):
        import numpy as np

        s = np.linspace(v[0], v[-2], 600)
        z = np.interp(s, v[0::2], v[1::2])
        return [q for a, b in zip(np.round(s, 2), z) for q in (a, b)]
    section(f, many)


@case("section_no_n", "1d")
def _(f):
    rows = [m for m in re.finditer(r"^#Mann=.*\n(?:[ \d.\-]+\n)+", f.t["g01"], re.M)][12]
    f.t["g01"] = f.t["g01"][:rows.start()] + f.t["g01"][rows.end():]


@case("section_n_zero", "1d")
def _(f):
    f.table("g01", "#Mann=", lambda v: [0.0 if i % 3 == 1 else x for i, x in enumerate(v)], both=3, per=9, at=12)


@case("htab_below_ground", "1d")
def _(f):
    rows = [m for m in re.finditer(r"^XS HTab Starting El and Incr=([\d.]+),(.*)$", f.t["g01"], re.M)][12]
    f.t["g01"] = f.t["g01"][:rows.start()] + f"XS HTab Starting El and Incr={float(rows.group(1)) - 30:g},{rows.group(2)}" + f.t["g01"][rows.end():]


@case("htab_too_low", "1d")
def _(f):
    f.sub("g01", r"^XS HTab Starting El and Incr=([\d.]+),.*$", r"XS HTab Starting El and Incr=\1,0.1, 20 ", 500)


@case("length_zero", "1d")
def _(f):
    rows = [m for m in re.finditer(r"^(Type RM Length L Ch R = 1 ,[^,]*),.*$", f.t["g01"], re.M)][12]
    f.t["g01"] = f.t["g01"][:rows.start()] + rows.group(1) + ",0,0,0" + f.t["g01"][rows.end():]


@case("no_initial_flow", "1d")
def _(f):
    f.sub("u01", r"^Initial Flow Loc=.*\n", "", 50)


@case("fd_long_step", "1d")
def _(f):
    f.line("p01", "Computation Interval", "10MIN")
    f.line("p01", "Output Interval", "10MIN")
    f.line("p01", "Mapping Interval", "10MIN")
    f.line("p01", "Instantaneous Interval", "10MIN")
    f.sub("p01", r"^UNET 1D Methodology=.*$", "UNET 1D Methodology=Finite Difference")


@case("fv_long_step", "1d")
def _(f):
    f.line("p01", "Computation Interval", "10MIN")
    f.line("p01", "Output Interval", "10MIN")
    f.line("p01", "Mapping Interval", "10MIN")
    f.line("p01", "Instantaneous Interval", "10MIN")


@case("fd_dry_river", "1d")
def _(f):
    f.sub("p01", r"^UNET 1D Methodology=.*$", "UNET 1D Methodology=Finite Difference")
    f.sub("u01", r"^(Initial Flow Loc=(?:[^,]*,){3}).*$", r"\g<1>0.1", 50)
    f.table("u01", "Lateral Inflow Hydrograph=", lambda v: [0.1] * len(v), both=1)


@case("section_double_station", "1d")
def _(f):
    rows = [m for m in re.finditer(r"^(Type RM Length L Ch R = 1 ,)([^,]*)(,.*)$", f.t["g01"], re.M)]
    a, b = rows[12], rows[13]
    f.t["g01"] = f.t["g01"][:b.start()] + b.group(1) + a.group(2) + b.group(3) + f.t["g01"][b.end():]


# ------------------------------------------------------------------ run


@contextmanager
def watching(worker: str, job: Path):
    """Somebody at the screen: every message box is written down and answered with its first button."""
    import cloudras

    here = LAB / "jobs/winpy"
    p = subprocess.Popen(["docker", "exec", worker, "bash", "-c", f"{cloudras.ENV} wine '{here}/tools/python.exe' -I '{cloudras.win(here / 'watch_windows.py')}' '{cloudras.win(job)}' {LIMIT_S}"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield
    finally:
        (job / "stop").write_text("")
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()


def run(name: str, kind: str, worker: str) -> dict:
    from openeap.hec import ras_run
    from openeap.hec.hms_model import HecError

    job = LAB / "jobs" / f"{worker}_loud_{kind}_{name}"
    shutil.rmtree(job, ignore_errors=True)
    shutil.copytree(LAB / f"jobs/loud_{kind}", job)
    note = {"case": name, "kind": kind}
    t0 = time.time()
    try:
        f = Files(job)
        CASES[name][1](f)
        f.put()
        prj = job / "openeap.prj"
        import cloudras

        prog = cloudras.use(worker)
        try:
            ras_run.plan_hours(prj.with_suffix(".p01"))
        except HecError:  # OpenEAP reads the dates only for its progress bar; HEC-RAS shall say itself what is wrong with them
            ras_run.plan_hours = lambda plan: 1.0
        with watching(worker, job):
            try:
                ras_run.compute(prog, prj, 1, LIMIT_S)
                note["ok"] = True
            except HecError as e:
                note["ok"], note["error"] = False, str(e)
        if (job / "boxes.json").exists():
            note["boxes"] = json.loads((job / "boxes.json").read_text())
        for k in ("p01.computeMsgs.txt", "p01.data_errors.txt", "bco01"):
            q = job / f"openeap.{k}"
            if q.exists():
                note[k] = q.read_text("cp1252", "replace").replace("\r\n", "\n")[:6000]
        note["files"] = sorted(q.name for q in job.iterdir() if q.is_file())
        h = job / "openeap.p01.hdf"
        if h.exists():
            import h5py

            try:
                with h5py.File(h) as g:
                    s = g.get("Results/Unsteady/Summary")
                    note["summary"] = {k: (v.decode() if isinstance(v, bytes) else str(v)) for k, v in s.attrs.items()} if s is not None else None
                    m = g.get("Results/Summary/Compute Messages (text)")
                    note["hdf_messages"] = m[()][0].decode("cp1252", "replace").replace("\r\n", "\n")[:6000] if m is not None else None
            except OSError as e:
                note["unread"] = str(e)
    except Exception as e:  # noqa: BLE001 - the next case still runs
        note["lab_error"] = f"{type(e).__name__}: {e}"
    note["s"] = round(time.time() - t0, 1)
    shutil.rmtree(job, ignore_errors=True)
    (LAB / "loud").mkdir(exist_ok=True)
    (LAB / "loud" / f"{kind}_{name}.json").write_text(json.dumps(note, indent=1))
    return note


if __name__ == "__main__":
    worker, kind, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    for name in names or [k for k, (kinds, _) in CASES.items() if kind in kinds and not (LAB / "loud" / f"{kind}_{k}.json").exists()]:
        n = run(name, kind, worker)
        print(f"{kind} {name}: {'ok' if n.get('ok') else 'failed'} {n['s']} s | {(n.get('lab_error') or n.get('error') or '')[:160]}".replace("\n", " "), flush=True)
