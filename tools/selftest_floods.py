"""Make the floods that `openeap selftest` compares with, out of runs of the self-test in the lab. Do it again when a change of OpenEAP moves its floods.

    openeap selftest lab --more
    python tools/selftest_floods.py lab/selftest.json"""

import json
import sys

import yaml

from openeap.hec import selftest
from openeap.plain import read_text, write_text

ran, known = json.loads(read_text(sys.argv[1])), selftest.lab()
versions = {k: v for k, v in ran["made_with"].items() if k in ("openeap", "HEC-HMS", "HEC-RAS")}
lines = ["# What the lab got at these miles below the dam: largest flow (cfs), highest water (ft above the streambed at the dam) and hours until it comes. Written by tools/selftest_floods.py",
         f"made_with: {json.dumps(versions)}", f"miles: {json.dumps(known['miles'])}", "cases:"]
for name, case in known["cases"].items():
    floods = ran["cases"].get(name, case)["floods"] or {}
    lines += [f"  {name}:"] + ["    more: true"] * bool(case.get("more")) + [f"    set: {yaml.safe_dump(case['set'], default_flow_style=True, width=1000, sort_keys=False).strip()}", "    floods:" + " {}" * (not floods)]
    for sid, places in floods.items():
        lines += [f"      {sid}:"] + [f"        - {json.dumps(p).replace(chr(34), '')}" for p in places]
write_text(selftest.DATA / "floods.yaml", "\n".join(lines) + "\n")
print({n: len(c["floods"]) for n, c in selftest.lab()["cases"].items()})
