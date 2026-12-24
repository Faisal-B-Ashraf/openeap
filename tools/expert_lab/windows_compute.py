"""Runs under Windows' own Python inside a worker: OpenEAP's real ras_run.compute on one plan, the outcome as one line of JSON.

    python -I windows_compute.py <folder with packages/ and src/> <model folder> <limit in s> [prepare]        prepare: lock_results | lock_temp
"""

import json
import sys
import time
from pathlib import Path

here, job, limit = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
sys.path[:0] = [str(here / "packages"), str(here / "src")]
from openeap.hec import programs, ras_run  # noqa: E402

prog = programs.Program("HEC-RAS", programs.RAS_URL, "OPENEAP_RAS", programs.MIN_RAS, Path(r"C:\Program Files (x86)\HEC\HEC-RAS\6.6"), "6.6")
held = None
if "lock_results" in sys.argv[4:]:  # as another program does that has the results open
    import ctypes

    held = ctypes.WinDLL("kernel32").CreateFileW(str(job / "openeap.p01.hdf"), 0x80000000, 1, None, 3, 0, None)
said, t = [], time.time()
out = {"held": held}
try:
    out["hdf"] = str(ras_run.compute(prog, job / "openeap.prj", 1, limit, lambda s: said.append(f"[{time.time() - t:.0f}] {s}")))
except ras_run.HecError as e:
    out.update(error=str(e), words=e.words)
except Exception as e:  # noqa: BLE001 - this is what a user would see
    out.update(crash=f"{type(e).__name__}: {e}")
print("RESULT " + json.dumps({**out, "said": said, "s": round(time.time() - t, 1)}))
