"""USGS 3DEP Elevation Point Query Service (EPQS) client, used to sample ground elevation
at downstream structures and at the dam toe.

Endpoint (public): https://epqs.nationalmap.gov/v1/json?x={lon}&y={lat}&units=Feet&wkid=4326
"""

from __future__ import annotations

from typing import Optional

import requests

URL = "https://epqs.nationalmap.gov/v1/json"


def point_elevation_ft(lat: float, lon: float) -> Optional[float]:
    r = requests.get(URL, params={"x": lon, "y": lat, "units": "Feet", "wkid": 4326, "includeDate": "false"}, timeout=30)
    r.raise_for_status()
    v = r.json().get("value")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v < -1000 else v
