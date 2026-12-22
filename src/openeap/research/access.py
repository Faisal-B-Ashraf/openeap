"""Building footprints and the road network around the flood, for the impact and access check (eap/impacts.py).

Roads come from every TIGER/Line road within 2 miles of the flood, so that a detour around it is seen. A road that
leaves that area counts as a way out. Footprints come from FEMA USA Structures: every building within 500 ft of the
flood, and every building along the roads that this wider flood would cut off. A HEC-RAS limit inside that zone
closes no more roads than the zone itself does, so any home it cuts off is already in the list.

Both go into files next to facts.json (roads.geojson, footprints.geojson); the facts carry the file name, the
count and the area covered.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import downstream as DS

ROAD_MARGIN_FT = 2 * 5280.0
FLOOD_MARGIN_FT = 500.0
TILE_FT = 3 * 5280.0
# every road a car or a fire engine can use: highways, streets, ramps, tracks, service drives, alleys, private roads and
# parking lot roads; not walkways, stairs, bike or bridle paths
DRIVABLE = DS.ROAD_MTFCC | {"S1640", "S1730", "S1740", "S1780"}
ROAD_FILE, FOOTPRINT_FILE = "roads.geojson", "footprints.geojson"


def _tiles(poly_xy, size_ft: float):
    """Boxes about size_ft on a side that together cover the polygon."""
    import shapely
    from shapely.geometry import box

    x0, y0, x1, y1 = poly_xy.bounds
    nx, ny = max(1, int(np.ceil((x1 - x0) / size_ft))), max(1, int(np.ceil((y1 - y0) / size_ft)))
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    shapely.prepare(poly_xy)
    for i in range(nx):
        for j in range(ny):
            b = box(x0 + i * dx, y0 + j * dy, x0 + (i + 1) * dx, y0 + (j + 1) * dy)
            if poly_xy.intersects(b):
                yield b


def _envelope(b, fr: DS.Frame) -> str:
    x0, y0, x1, y1 = b.bounds
    (a, c), (d, e) = fr.lonlat([[x0, y0], [x1, y1]])
    return f"{a:.6f},{c:.6f},{d:.6f},{e:.6f}"


def road_network(http, area_xy, fr: DS.Frame) -> list[dict]:
    """Every drivable TIGER/Line road touching the area: {"name", "mtfcc", "coords"} (lon/lat)."""
    seen, out = set(), []
    for b in _tiles(area_xy, TILE_FT):
        for layer, kind in DS.ROAD_LAYERS.items():
            if kind != "road":
                continue
            for f in DS._arcgis(http, f"{DS.TIGER}/{layer}", {"geometry": _envelope(b, fr),
                                                              "geometryType": "esriGeometryEnvelope",
                                                              "outFields": "*", "returnGeometry": "true"}):
                code = str(DS._attr(f, "MTFCC") or "")
                if code and code not in DRIVABLE:
                    continue
                name = str(DS._attr(f, "NAME", "FULLNAME", "BASENAME") or "").strip()
                for part in (f.get("geometry") or {}).get("paths") or []:
                    c = tuple((round(float(p[0]), 6), round(float(p[1]), 6)) for p in part)
                    key = (min(c, c[::-1]), name)
                    if len(c) > 1 and key not in seen:
                        seen.add(key)
                        out.append({"name": name, "mtfcc": code, "coords": [list(p) for p in c]})
    return out


def footprints(http, zone_xy, fr: DS.Frame) -> list[dict]:
    """FEMA USA Structures footprints in the zone: geometry, id, address, occupancy and population estimate."""
    import shapely
    from shapely.geometry import mapping

    shapely.prepare(zone_xy)
    seen, out = set(), []
    fields = "OBJECTID,BUILD_ID,OCC_CLS,PROP_ADDR,PROP_CITY,POP_MEDIAN"
    for b in _tiles(zone_xy, TILE_FT / 3):
        for f in DS._arcgis(http, DS.USA_STRUCTURES, {"geometry": _envelope(b, fr), "geometryType": "esriGeometryEnvelope",
                                                      "outFields": fields, "returnGeometry": "true",
                                                      "resultRecordCount": 2000}):
            oid = DS._attr(f, "OBJECTID", "BUILD_ID")
            rings = (f.get("geometry") or {}).get("rings") or []
            if oid in seen or not rings:
                continue
            seen.add(oid)
            g = DS._esri_polygon(rings)
            if g is None or g.is_empty or not zone_xy.intersects(shapely.transform(g, lambda a: fr.xy(a))):
                continue
            g = shapely.transform(g, lambda a: np.round(a, 7))
            out.append({"geometry": json.loads(json.dumps(mapping(g))), "id": DS._attr(f, "BUILD_ID", "OBJECTID"),
                        "addr": DS._attr(f, "PROP_ADDR"), "city": DS._attr(f, "PROP_CITY"),
                        "occ": DS._attr(f, "OCC_CLS") or "Unclassified", "pop": DS._attr(f, "POP_MEDIAN")})
    return out


def ras_limits(project) -> list:
    """The inundation limits already imported from HEC-RAS, if any (shapely, lon/lat)."""
    from shapely.geometry import shape

    rdir = project.path(project.ras_results_dir) if getattr(project, "ras_results_dir", None) else None
    out = []
    for p in sorted(rdir.glob("inundation_*.geojson")) if rdir and rdir.exists() else []:
        d = json.loads(p.read_text())
        out += [shape(f["geometry"]) for f in d.get("features", [d]) if f.get("geometry")]
    return out


def gather(http, floods: list, dam: tuple[float, float], outdir: Path) -> dict[str, Any]:
    """Fetch roads and footprints around the flood polygons (shapely, lon/lat) and write them to outdir."""
    import shapely
    from shapely.geometry import mapping

    from ..eap.impacts import RoadNetwork, filled

    fr = DS.Frame(*dam)
    flood = shapely.union_all([shapely.transform(g, lambda a: fr.xy(a)).buffer(0) for g in floods])
    wide = filled(flood.buffer(FLOOD_MARGIN_FT))
    area = filled(flood.buffer(ROAD_MARGIN_FT)).simplify(200.0)
    roads = road_network(http, area, fr)
    cl = RoadNetwork(roads, area, fr).close(wide)
    zone = wide
    if len(cl.cut):  # and the homes along the roads this wider flood would cut off
        zone = shapely.union_all([wide, shapely.union_all(shapely.buffer(cl.cut, FLOOD_MARGIN_FT))])
    feet = footprints(http, zone, fr)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / ROAD_FILE).write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": r["coords"]},
         "properties": {"name": r["name"], "mtfcc": r["mtfcc"]}} for r in roads]}))
    (outdir / FOOTPRINT_FILE).write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": f["geometry"], "properties": {k: v for k, v in f.items() if k != "geometry"}}
        for f in feet]}))
    back = lambda g: json.loads(json.dumps(mapping(shapely.transform(g.simplify(20.0), lambda a: np.round(fr.lonlat(a), 6)))))  # noqa: E731
    return {"roads": {"file": ROAD_FILE, "count": len(roads), "area": back(area)},
            "footprints": {"file": FOOTPRINT_FILE, "count": len(feet), "zone": back(zone)}}


def load(ev) -> Optional[dict[str, Any]]:
    """What research saved: {"footprints", "roads", "area", "zone"}, or None if it has not run."""
    if ev is None or not getattr(ev, "path", None):
        return None
    a, b = ev.first("downstream.road_network"), ev.first("downstream.footprints")
    here = Path(ev.path).parent
    if not b or not (here / b["file"]).exists():
        return None
    fc = json.loads((here / b["file"]).read_text())
    out = {"footprints": [{"geometry": f["geometry"], **f["properties"]} for f in fc["features"]], "zone": b.get("zone"),
           "roads": [], "area": None}
    if a and (here / a["file"]).exists():
        fc = json.loads((here / a["file"]).read_text())
        out["roads"] = [{"coords": f["geometry"]["coordinates"], **f["properties"]} for f in fc["features"]]
        out["area"] = a.get("area")
    return out
