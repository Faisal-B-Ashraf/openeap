"""How far the water runs that comes to a place last: the longest way from the divide down, which sets the lag time of a watershed (NRCS NEH 630 Ch. 15).

The national map gives its main stem, which begins some way below the divide and is not always the longest way. Above a lake it can end after a few hundred feet, and a side channel leads up the river that it leaves: at a dam in
Texas that gave 582 miles in a watershed of 9.5 square miles. So the way is followed over the lidar's ground, inside the watershed of the map."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from . import overland as OV
from . import own_stream as OS
from . import sources as S

USUAL = (0.5, 2.0)  # times the length that the NRCS gives for a watershed of the area (NEH 630 eq. 15-5)
WALL_FT = 1000.0  # the divide of the map is a wall so high, so that all of the water comes to the watershed's lower end


def usual(ft: Optional[float], sqmi: float) -> bool:
    """Whether a watershed of this area can well have a way of water so long."""
    return bool(ft) and USUAL[0] <= ft / S.neh_flow_length_ft(sqmi) <= USUAL[1]


def longest(http, land: dict, foot: tuple[float, float], state: Optional[str] = None, ground=None) -> tuple[float, list[tuple[float, float]]]:
    """(feet, the line in longitude and latitude) of the longest way of water inside this watershed of the map (land), from its divide down to its lower end (foot). ground: a piece of the lidar's ground that is there already."""
    import shapely
    from pyproj import Transformer
    from rasterio import features
    from scipy import ndimage
    from shapely.geometry import box, shape

    from ..hec import ground as G

    epsg, _ = G.projection(*foot, state)
    to = Transformer.from_crs(4326, epsg, always_xy=True)
    area = shapely.transform(shape(land), lambda p: np.column_stack(to.transform(p[:, 0], p[:, 1]))).buffer(0)
    x0, y0, x1, y1 = area.bounds
    step = max(OS.CELL_FT, max(x1 - x0, y1 - y0) / OS.MOST)
    if ground is None or ground.epsg != epsg or ground.step > step or not box(ground.x0, ground.y1 - ground.step * ground.z.shape[0], ground.x0 + ground.step * ground.z.shape[1], ground.y1).contains(area):
        ground = G.fetch(area.buffer(3 * step), epsg, step, http)
    step, wide = ground.step, ground.z.shape[1]
    inside = features.geometry_mask([area.buffer(0.75 * step)], ground.z.shape, ground.transform, invert=True) & np.isfinite(ground.z)
    if not inside.any():
        raise ValueError("the lidar has no ground in this watershed")
    part, _ = ndimage.label(inside, np.ones((3, 3)))
    inside = part == np.bincount(part[inside]).argmax()  # and not an island of the map's beside it
    rows, cols = np.nonzero(inside)
    at = np.array(to.transform(*foot))
    k = int(np.hypot(ground.x0 + (cols + 0.5) * step - at[0], ground.y1 - (rows + 0.5) * step - at[1]).argmin())
    z = np.where(inside, ground.z, np.nanmax(ground.z) + WALL_FT)
    z[rows[k], cols[k]] = np.nan  # the only way out
    dr = OS.Drainage(G.Ground(z, ground.x0, ground.y1, step, epsg))
    _, far = dr.above(np.array([rows[k] * wide + cols[k]]), inside)
    path = OS._smooth(dr.xy(dr.way(far)), step)
    return OV._long(path), [tuple(q) for q in OV._lonlat(to, path).round(6).tolist()]


def of(http, comid: int, land: Optional[dict], state: Optional[str] = None, always: bool = False, ground=None) -> dict[str, Any]:
    """The flow length of a watershed of the map: total_ft, and by whom ("lidar", "map" or "formula"), with the map's own channel_ft, extension_ft and map_ft. comid: the piece of the stream whose lower end is the watershed's (land).
    always: over the lidar's ground in any case, and not only where the map's length is unusual for such an area."""
    pieces = S.nldi_navigate(http, comid, "UM", "flowlines", 1000.0)
    out: dict[str, Any] = {**S.flow_length_ft(pieces, land), "by": "map"}
    out["map_ft"] = out["total_ft"]
    if not land:
        return out
    sqmi = S.geodesic_area_sqmi(land)
    if not always and usual(out["total_ft"], sqmi):
        return out
    try:
        own = [f for f in pieces if str((f.get("properties") or {}).get("nhdplus_comid")) == str(comid)]
        if not own:
            raise ValueError("the stream service did not give the line of the stream at the watershed's lower end")
        ft, line = longest(http, land, S.flowline_coords(own)[-1], state, ground)
        out.update(total_ft=round(ft, -1), by="lidar", line=line)
    except Exception as e:  # noqa: BLE001 - the terrain's service does not answer, or the map has no line there
        out["failed"] = str(e) or type(e).__name__
        if not usual(out["total_ft"], sqmi):
            out.update(total_ft=round(S.neh_flow_length_ft(sqmi), -1), by="formula")
    return out
