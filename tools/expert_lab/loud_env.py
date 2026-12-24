"""What HEC-RAS does when the computer, not the model, is the trouble: strange folder names, a locked file, a crash of the solver, another decimal sign.

    python loud_env.py <worker> <model folder> <windows python folder> <out folder> [case ...]        all under the folder the worker sees
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ENV = "export DISPLAY=:99 WINEPREFIX=/runtime/wine-seed/prefix WINEDEBUG=-all PYTHONIOENCODING=utf-8 LC_ALL=C.UTF-8; "
INTL = r"HKCU\Control Panel\International"
CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


class Lab:
    def __init__(self, worker: str, model: Path, py: Path):
        self.worker, self.model, self.py, self.job = worker, model, py, model.parent / f"{worker}_env"
        self.after: list = []

    def sh(self, line: str, limit: float = 30) -> str:
        r = subprocess.run(["docker", "exec", self.worker, "bash", "-c", ENV + line], capture_output=True, timeout=limit)
        return (r.stdout + r.stderr).decode("utf-8", "replace")

    def copy(self, to: Path) -> Path:
        shutil.rmtree(to, ignore_errors=True)
        shutil.copytree(self.model, to)
        for f in to.glob("openeap.p01.hdf"):
            f.unlink()
        return to

    def compute(self, job: Path, limit: int = 90, *more: str) -> dict:
        win = "Z:" + str(job).replace("/", "\\")
        here = "Z:" + str(self.py).replace("/", "\\")
        out = self.sh(f"cd {shlex.quote(str(self.py))} && wine tools/python.exe -I windows_compute.py {shlex.quote(here)} {shlex.quote(win)} {limit} {' '.join(more)}", limit + 40)
        line = next((x for x in out.splitlines() if x.startswith("RESULT ")), "")
        return json.loads(line[7:]) if line else {"lab_error": out[-1500:]}


@case
def sound(L): return L.compute(L.copy(L.job))
@case
def folder_with_spaces_and_signs(L): return L.compute(L.copy(L.job.with_name("ras env (Smith's dam) & co, #2")))
@case
def folder_with_accents(L): return L.compute(L.copy(L.job.with_name("ras_env_José_Müller")))
@case
def folder_not_latin(L): return L.compute(L.copy(L.job.with_name("ras_env_水库")))
@case
def folder_long(L):
    top = L.job.with_name("ras_env_long")
    shutil.rmtree(top, ignore_errors=True)
    return L.compute(L.copy(top.joinpath(*["a folder with a rather long name for a dam project"] * 4)))


@case
def results_open_elsewhere(L):
    job = L.copy(L.job)
    shutil.copy(L.model / "openeap.p01.hdf", job / "openeap.p01.hdf")
    return L.compute(job, 90, "lock_results")


@case
def solver_dies(L):
    def kill():
        for _ in range(60):
            time.sleep(1)
            if "RasUnsteady" in (ps := L.sh("ps ax")):
                time.sleep(4)
                for line in ps.splitlines():
                    if "RasUnsteady" in line:
                        L.sh(f"kill -9 {line.split()[0]}")
                return
    threading.Thread(target=kill, daemon=True).start()
    return L.compute(L.copy(L.job))


@case
def decimal_comma(L):
    L.sh(f'wine reg add "{INTL}" /v sDecimal /d , /f; wine reg add "{INTL}" /v sThousand /d . /f')
    L.after.append(lambda: L.sh(f'wine reg add "{INTL}" /v sDecimal /d . /f; wine reg add "{INTL}" /v sThousand /d , /f'))
    return L.compute(L.copy(L.job))


@case
def terrain_gone(L):
    job = L.copy(L.job)
    for f in list(job.glob("Terrain/*")) + list(job.glob("openeap.g01.hdf")):
        f.unlink()
    return L.compute(job)


@case
def unix_line_ends(L):
    job = L.copy(L.job)
    for k in ("g01", "u01", "p01", "prj"):
        f = job / f"openeap.{k}"
        f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    return L.compute(job, 45)


if __name__ == "__main__":
    lab, to = Lab(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()), Path(sys.argv[4])
    to.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[5:] or CASES:
        t = time.time()
        try:
            n = CASES[name](lab)
        except Exception as e:  # noqa: BLE001 - the next case still runs
            n = {"lab_error": f"{type(e).__name__}: {e}"}
        finally:
            while lab.after:
                lab.after.pop()()
            lab.sh("wineserver -k; sleep 0.5; true")
        (to / f"env_{name}.json").write_text(json.dumps({"case": name, **n}, indent=1))
        print(f"{name}: {'ok' if n.get('hdf') else 'failed'} {time.time() - t:.0f} s | {n.get('lab_error') or n.get('crash') or n.get('error') or ''}"[:400], flush=True)
    for d in lab.job.parent.glob(f"{lab.worker}_env*"):
        shutil.rmtree(d, ignore_errors=True)
    for d in lab.job.parent.glob("ras*env*"):
        shutil.rmtree(d, ignore_errors=True)
