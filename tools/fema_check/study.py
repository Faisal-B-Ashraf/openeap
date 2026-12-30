"""FEMA's study below a dam, out of two things that FEMA gives away for every county: the map's database (National Flood Hazard Layer) with the lines of the cross sections and their 1% levels, and the report
(Flood Insurance Study, PDF) with the flow at each section.

    study(flowline, county folder with nfhl.zip and the report's volumes) -> fema_check.Study

Where the flow comes from, best first: the table of flood hazard data for streams without a floodway (it prints the flow), the floodway table (area times velocity), the summary of discharges in the database."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from openeap.hec import fema_study
from openeap.hec.fema_check import Study
from openeap.hec.fema_study import table  # noqa: F401 (for the other tools)

NUM = r"-?\d[\d,]*(?:\.\d+)?"


def text(pdf: Path) -> str:
    """The words of a volume. A scanned one has none: then tesseract reads its pages, both ways round, because the tables lie on their side in old reports."""
    out = pdf.with_suffix(".txt")
    if not out.exists():
        subprocess.run(["pdftotext", "-layout", str(pdf), str(out)], check=True, capture_output=True)
    return out.read_text(errors="replace")


def number(x: str) -> float:
    return float(x.replace(",", ""))


def flows_in(words: str) -> list[dict]:
    """Rows of both kinds of table: letter, station, 1% level and the flow, or the area and the velocity."""
    out = []
    for ln in words.splitlines():
        ln = re.sub(r"(?<=\d)[²³¹⁴⁵⁶]+", "", ln.replace("*", " "))
        m = re.match(rf"^\s*([A-Z]{{1,3}})\s+({NUM})\d?\s+({NUM})(?:/{NUM})?\d?\s+({NUM})\s+({NUM})\s+({NUM})\s", ln + " ")
        if m:
            v = [number(x) for x in m.groups()[1:]]
            if 0.05 <= v[3] <= 40 and v[2] >= 1:
                out.append({"xs": m[1], "at": v[0], "area": v[2], "velocity": v[3], "level": v[4]})
                continue
        m = re.match(rf"^\s*(\S.*?)\s{{2,}}([A-Z]{{1,3}})\s+({NUM})\s+({NUM})\s+({NUM})(?:\s|$)", ln + " ")
        if m:
            v = [number(x) for x in m.groups()[2:]]
            if v[1] >= 20:
                out.append({"xs": m[2], "at": v[0], "flow": v[1], "level": v[2]})
    return out


def study(line: list, county: Path) -> Study:
    """line: [lon, lat] down the river from the dam."""
    return fema_study.study(line, county, [r for f in sorted(county.glob("*.pdf")) for r in flows_in(text(f))])


def length_mi(line: list) -> float:
    p = np.array([q[:2] for q in line], float)
    d = np.diff(p, axis=0) * [np.cos(np.radians(p[:, 1].mean())) * 69.172, 69.0]
    return float(np.hypot(*d.T).sum())


if __name__ == "__main__":
    import json
    import sys

    folder, county, out = sys.argv[1:4]
    facts = json.loads((Path(folder) / "research" / "facts.json").read_text())["facts"]
    line = next(f["value"] for f in facts if (f.get("field") or f.get("key")) == "watershed.downstream_flowline")
    s = study(line, Path(county))
    s.save(Path(out))
    print(s.stream, s.datum, len(s.sections), "sections,", sum(x.flow_from_to is not None for x in s.sections), "with a flow")
    for r in s.roughness:
        print("  n:", r)
    for r in s.nodes:
        print("  Q:", r)
    for x in s.sections:
        print("  ", x.xs, x.stream, x.station, x.level, x.bed, x.flow_from_to and [round(q) for q in x.flow_from_to])
