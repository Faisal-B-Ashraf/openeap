"""Runs under Windows' own Python inside a worker: writes down every message window HEC-RAS opens, closes those that stop it, and goes on until
<folder>/stop exists.

    python watch_windows.py <folder> <seconds>
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dialogs import STOPS, boxes, press  # noqa: E402

folder, end = Path(sys.argv[1]), time.time() + float(sys.argv[2])
seen = []
while time.time() < end and not (folder / "stop").exists() and len(seen) < 40:
    for b in boxes():
        x = {k: b[k] for k in ("kind", "title", "says", "buttons")}
        if b["kind"] in STOPS or x not in seen:
            seen.append(x)
            (folder / "boxes.json").write_text(json.dumps(seen))
        if b["kind"] in STOPS:
            press(b)
            time.sleep(0.3)
    time.sleep(0.7)
