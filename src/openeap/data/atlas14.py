"""NOAA Atlas 14 precipitation-frequency client (Hydrometeorological Design Studies Center).

Endpoint (public): https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text_mean.csv
  ?lat=..&lon=..&data=depth&units=english&series=pds
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .. import net
from ..plain import read_text, write_text

URL = "https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text_mean.csv"

_DUR_RE = re.compile(r"^\s*(\d+)-(min|hr|day)\s*:?\s*$", re.I)


def duration_hours(label: str) -> Optional[float]:
    m = _DUR_RE.match(label.strip().rstrip(":"))
    if not m:
        return None
    n, u = float(m.group(1)), m.group(2).lower()
    return n / 60.0 if u == "min" else n if u == "hr" else n * 24.0


class DDF:
    """Depth-duration-frequency table: depths[ari][duration_hr] = inches."""

    def __init__(self, depths: dict[int, dict[float, float]], meta: dict[str, str]):
        self.depths = depths
        self.meta = meta

    @property
    def aris(self) -> list[int]:
        return sorted(self.depths)

    def durations(self, ari: int) -> list[float]:
        return sorted(self.depths[ari])

    def depth(self, ari: int, duration_hr: float) -> float:
        import numpy as np

        d = self.depths[ari]
        xs = sorted(d)
        if duration_hr in d:
            return d[duration_hr]
        # log-log interpolation between tabulated durations
        return float(np.exp(np.interp(np.log(duration_hr), np.log(xs), np.log([d[x] for x in xs]))))

    def to_dict(self) -> dict:
        return {"meta": self.meta, "depths_in": {str(a): {str(k): v for k, v in d.items()} for a, d in self.depths.items()}}


def parse_csv(text: str) -> DDF:
    aris: list[int] = []
    depths: dict[int, dict[float, float]] = {}
    meta: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "ARI (years)" in line or "by duration for ARI" in line:
            aris = [int(x) for x in re.findall(r"\d+", line.split(":", 1)[1])]
            depths = {a: {} for a in aris}
            continue
        if line.startswith("NOAA Atlas 14"):
            meta["volume"] = line
        if ":" in line and aris:
            label, rest = line.split(":", 1)
            hr = duration_hours(label)
            if hr is None:
                continue
            vals = [v.strip() for v in rest.split(",") if v.strip()]
            if len(vals) != len(aris):
                continue
            for a, v in zip(aris, vals):
                depths[a][hr] = float(v)
    if not aris or not any(depths.values()):
        raise ValueError("Could not parse an Atlas 14 depth table from the text")
    return DDF(depths, meta)


def fetch(lat: float, lon: float, cache_path: Optional[Path] = None) -> DDF:
    if cache_path and Path(cache_path).exists():
        return parse_csv(read_text(cache_path))
    r = net.get(URL, params={"lat": lat, "lon": lon, "data": "depth", "units": "english", "series": "pds"}, timeout=60)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        write_text(cache_path, r.text)
    return parse_csv(r.text)
