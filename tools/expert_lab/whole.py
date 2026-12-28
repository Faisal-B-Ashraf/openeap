"""The whole way on one of the lab's dams, as a user goes it: both programs run, what the checks say about the finished run, then the gates, the maps and the EAP document made from it. After that
the troubleshooter: a wrong value on OpenEAP's variable lists, both programs run, the first way out taken, both programs run again, and what that did to the flood.

    python whole.py <dam> 1d|2d <worker> <program:key=value> [...]        e.g. whole.py SC01151 1d ras4 ras:sunny_day_formation_hr=0.02 hms:hydrology.lag_hr=20

Every mistake starts from the unaltered project. The project stays in <lab>/jobs/whole/<dam>_<kind>.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time

import lab

HOME = lab.JOBS / "whole"


def say(s: str) -> None:
    print(f"   {time.strftime('%H:%M:%S')} {s}", flush=True)


class Whole:
    def __init__(self, dam: str, kind: str, worker: str):
        import world
        import cloudras
        from openeap.hec import session
        from openeap.research import sources

        lab.patch_hms()
        self.S, self.prog = session, cloudras.use(worker)
        pack = world.Pack(lab.PACKS / dam)
        sources.Http = lambda *a, **k: world.PackHttp(pack)
        self.home = HOME / f"{dam}_{kind}"
        self.project = self.home / "project.yaml"
        if not self.project.exists():
            world.make_project(pack, self.home)
            lab.settings(self.home, method=kind, terrain_ft=10, cores=1, length_mi=2.0, roads="blocked", **({"n_by": "one", "cell_ft": 80} if kind == "2d" else {}))
            shutil.copy(self.project, self.home / "sound.yaml")

    def sound(self) -> None:
        shutil.copy(self.home / "sound.yaml", self.project)
        for f in ("doctor.json", "doctor_log.json", "doctor_log.md"):
            (self.home / "out/hec" / f).unlink(missing_ok=True)

    def run(self) -> None:
        self.S.run_programs(self.project, "all", say)

    def document(self) -> None:
        """The gates, the maps and the EAP from these runs, on the command line and without any web service."""
        c = subprocess.run([sys.executable, "-X", "utf8", "-m", "openeap.cli", "run", str(self.project), "--offline", "--through", "eap"], capture_output=True, text=True, encoding="utf-8")
        said = (c.stdout + c.stderr).strip().splitlines()
        print(f"   DOCUMENT: {'made' if (self.home / 'out/EAP_draft.docx').exists() else 'NOT MADE'}, exit code {c.returncode}", *said[-40:], sep="\n      ", flush=True)

    def open(self):
        r = self.S.open_run(self.project)
        why = self.S.prepare(r)
        if why:
            raise SystemExit(why)
        return r


def show(found) -> None:
    for f in found:
        print(f"   [{f.severity}] {f.id}: {f.says}")
        for x in f.fixes:
            print(f"        {x.sure:.2f} {x.kind}: {x.label}  -> {json.dumps(x.changes)}  {x.effect}")


def main() -> None:
    from openeap.expert import doctor
    from openeap.hec.hms_model import HecError

    dam, kind, worker, *mistakes = sys.argv[1:]
    w = Whole(dam, kind, worker)
    for m in ["", *mistakes]:
        print(f"\n===== {dam} {kind} {m or 'as OpenEAP suggests it'}", flush=True)
        w.sound()
        key = ""
        if m:
            program, rest = m.split(":", 1)
            key, value = rest.split("=", 1)
            say("; ".join(w.S.edit(w.project, w.open(), program, {key: value})))
            print("   ASKED BEFORE THE RUN:", "; ".join(f.says for f in doctor.entered(w.open())) or "nothing")
        for turn in range(3):
            try:
                w.run()
                found = [f for f in doctor.state(w.open())["findings"]]
            except HecError as e:
                print("   STOPPED:", e)
                found = doctor.state(w.open())["findings"]
            show(found)
            ask = [f for f in found if f.question and f.severity != "note"]
            if not m or not ask or turn == 2:
                break
            mine = [f for f in ask if f.source != "entry" and any(key in c for x in f.fixes for c in x.changes.values())]  # the one about the planted value
            print(f"   NAMED AFTER THE RUN: {', '.join(f.id for f in mine) or 'NOT THE PLANTED VALUE'}")
            f = (mine or ask)[0]
            o = f.question.options[f.question.recommended]
            print(f"   -> takes: {o.label}", flush=True)
            for ln in doctor.change(w.project, w.open(), f, o.changes, why=o.means):
                say(ln)
        r = w.open()
        for row in doctor.log(r):
            if row["did"] == "changed":
                print("   BEFORE AND AFTER:", doctor.in_words(doctor.compare(row.get("before") or {}, row.get("after") or {})))
        print("   ANSWER:", json.dumps(doctor.numbers(r))[:600], flush=True)
        if not m:
            w.document()


if __name__ == "__main__":
    main()
