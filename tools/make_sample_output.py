"""Regenerate examples/lake_needwood/sample_output.

Runs every stage on a scratch copy of the worked example (offline, with the stored research facts),
writes synthetic HEC-RAS results, approves every WARN and SIGNOFF item as "Test Engineer, PE" (the
sample shows a complete draft; a real EAP needs a real engineer's review), builds the EAP and the HEC
setup sheets, and copies the output into sample_output. Run from the repository root:

    python tools/make_sample_output.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from openeap.hec import hms, ras
from openeap.pipeline import Run, stage_breach, stage_eap, stage_hydraulics, stage_hydrology, stage_intake, stage_research
from openeap.project import Project

EX = Path(__file__).resolve().parents[1] / "examples" / "lake_needwood"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "lake_needwood"
        shutil.copytree(EX, dst, ignore=shutil.ignore_patterns("out", "signoffs.yaml", "sample_output"))
        r = Run(Project.load(dst / "project.yaml"), dst / "out", offline=True)
        for stage in (stage_intake, stage_hydrology, stage_breach):
            rep = stage(r)
            if rep.failures:
                sys.exit(f"{rep.stage}: " + "; ".join(c.message for c in rep.failures))
        r.save()
        subprocess.check_call([sys.executable, str(dst / "make_synthetic_ras_results.py"),
                               str(dst / "out" / "calc_record.json"), str(dst / "ras_results")])
        if stage_hydraulics(r).failures:
            sys.exit("hydraulics failed")
        stage_research(r)
        for st in ("research", "intake", "hydrology", "breach", "hydraulics"):
            for c in r.reports[st].needs_signoff():
                r.signoffs.record(c.id, "approve", "Test Engineer, PE", "sample output", c.value)
        rep = stage_eap(r)
        if rep.failures:
            sys.exit("eap: " + "; ".join(c.message for c in rep.failures))
        hms.write_setup(r, r.outdir / "hec")
        ras.write_setup(r, r.outdir / "hec")
        r.save()
        out = EX / "sample_output"
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(r.outdir, out, ignore=shutil.ignore_patterns("sheets_drawn.json"))  # that one only helps to keep the map sheets on the computer that drew them
        shutil.rmtree(EX / "ras_results", ignore_errors=True)
        shutil.copytree(dst / "ras_results", EX / "ras_results")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
