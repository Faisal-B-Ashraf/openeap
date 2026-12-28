"""NOAA Atlas 14 precipitation-frequency client (Hydrometeorological Design Studies Center).

Endpoint (public): https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text_mean.csv
  ?lat=..&lon=..&data=depth&units=english&series=pds

The atlas covers every state but Oregon and Washington (https://www.weather.gov/owp/hdsc_currentpf). NOAA Atlas 15, which will replace it, is due in
September 2027 at the earliest (https://water.noaa.gov/about/atlas15, read in December 2026).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

from .. import net
from ..plain import Said, read_text, write_text
from ..states import code

URL = "https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text_mean.csv"
PAGE = "https://hdsc.nws.noaa.gov/pfds/"
# Where the rain of a design storm is found in the two states without a table
ATLAS2 = "NOAA Atlas 2 gives the 100-year rain of 24 hours at a point (https://www.weather.gov/owp/hdsc_noaa_atlas2)"
ELSEWHERE = {
    "OR": "Oregon's own maps of 24-hour rain go up to the 1,000-year storm (ODOT report SPR 656, "
          "https://www.oregon.gov/ODOT/Programs/ResearchDocuments/SPR656_Rainfall_Analysis_Final_Report_web.pdf). " + ATLAS2,
    "WA": "Washington's dam safety office says how to make a design storm (Technical Note 3, "
          "https://apps.ecology.wa.gov/publications/documents/9255g.pdf). " + ATLAS2,
}


def missing(state: Optional[str]) -> Optional[str]:
    """The two letters of a state that the atlas does not cover, else None."""
    return code(state) if code(state) in ELSEWHERE else None

_DUR_RE = re.compile(r"^\s*(\d+)-(min|hr|day)\s*:?\s*$", re.I)
_PLACE_RE = re.compile(r"^(latitude|longitude)\s*:\s*(-?\d+(?:\.\d+)?)", re.I)
SAME_MI = 0.5  # the atlas has a value every half minute, about half a mile: a table made this near to the dam is the dam's
FAR_MI = 10.0  # a table that somebody saved for the middle of the watershed lies miles from the dam, one from further away belongs to another place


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
    def place(self) -> Optional[tuple[float, float]]:
        """Latitude and longitude of the point that the table is for, or None where it does not say."""
        try:
            return float(self.meta["latitude"]), float(self.meta["longitude"])
        except KeyError:
            return None

    def miles_from(self, lat: Optional[float], lon: Optional[float]) -> Optional[float]:
        """How far that point lies from this one, or None where either is not known."""
        if self.place is None or lat is None or lon is None:
            return None
        return math.hypot(self.place[0] - lat, (self.place[1] - lon) * math.cos(math.radians(lat))) * 69.0

    def elsewhere(self, lat: Optional[float], lon: Optional[float], area_sqmi: Optional[float] = None) -> Optional[float]:
        """The same distance where it is too far for a dam at this point with this watershed, else None."""
        off = self.miles_from(lat, lon)
        return off if off is not None and off > max(FAR_MI, 2.0 * math.sqrt(area_sqmi or 0.0)) else None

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
        if at := _PLACE_RE.match(line):
            meta[at.group(1).lower()] = at.group(2)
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
        raise Said("there is no NOAA Atlas 14 table of rain depths in it")
    return DDF(depths, meta)


def kept(path: Optional[Path], lat: float, lon: float) -> Optional[DDF]:
    """The table that OpenEAP fetched for this place before. None where there is none, or where it is for another place: the dam's point was changed since, or the folder copied for another dam."""
    if not path or not Path(path).exists():
        return None
    try:
        ddf = parse_csv(read_text(path))
    except ValueError:  # an older OpenEAP was stopped while it wrote the file
        return None
    return ddf if (ddf.miles_from(lat, lon) or 0.0) <= SAME_MI else None


def fetch(lat: float, lon: float, cache_path: Optional[Path] = None) -> DDF:
    before = kept(cache_path, lat, lon)
    if before is not None:
        return before
    text = net.get(URL, params={"lat": lat, "lon": lon, "data": "depth", "units": "english", "series": "pds"}, timeout=60).text
    try:
        ddf = parse_csv(text)
    except Said:  # what it says instead is no table, and must not be kept as one
        raise Said(f"NOAA has no Atlas 14 table for {lat:.4f}, {lon:.4f}. The atlas covers every state but Oregon and Washington") from None
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        write_text(cache_path, text)
    return ddf
