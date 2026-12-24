"""Read a GIS file the engineer supplies (a county's tax parcels, say) into WGS84 GeoJSON: a zipped or plain
shapefile (with its .prj), a GeoPackage, or GeoJSON. County files usually come in a state plane coordinate
system; the .prj (or the GeoPackage's spatial reference table) says which, and pyproj converts it."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np


def _to_wgs84(geoms: list, crs) -> list:
    import shapely
    from pyproj import CRS, Transformer

    src = CRS.from_user_input(crs)
    if src.to_epsg() == 4326:
        return geoms
    tr = Transformer.from_crs(src, CRS.from_epsg(4326), always_xy=True)

    def f(a):
        x, y = tr.transform(a[:, 0], a[:, 1])
        return np.column_stack([x, y])

    return [shapely.transform(g, f) for g in geoms]


def _shapefile(shp: Path) -> tuple[list, list, Optional[str]]:
    import shapefile
    from shapely.geometry import shape

    geoms, props = [], []
    with shapefile.Reader(str(shp)) as r:  # closed at once: Windows cannot delete an open file
        fields = [f[0] for f in r.fields[1:]]
        for sr in r.iterShapeRecords():
            if sr.shape.shapeType == 0:
                continue
            geoms.append(shape(sr.shape.__geo_interface__))
            props.append(dict(zip(fields, sr.record)))
    prj = shp.with_suffix(".prj")
    if not prj.exists():
        prj = next((p for p in shp.parent.glob("*.prj") if p.stem.lower() == shp.stem.lower()), prj)
    return geoms, props, prj.read_text(errors="ignore") if prj.exists() else None


def _gpkg_wkb(blob: bytes) -> bytes:
    """Strip the GeoPackage binary header from a geometry blob."""
    if blob[:2] != b"GP":
        return blob
    flags = blob[3]
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 0x07]
    return blob[8 + env:]


def _geopackage(path: Path, layer: Optional[str] = None) -> tuple[list, list, Optional[str]]:
    import shapely

    con = sqlite3.connect(str(path))
    try:
        rows = con.execute("SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns").fetchall()
        if not rows:
            raise ValueError("no feature layers in the GeoPackage")
        table, col, srs = next((r for r in rows if r[0] == layer), rows[0])
        wkt = con.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?", (srs,)).fetchone()
        cur = con.execute(f'SELECT * FROM "{table}"')
        names = [d[0] for d in cur.description]
        gi = names.index(col)
        geoms, props = [], []
        for row in cur:
            if row[gi] is None:
                continue
            geoms.append(shapely.from_wkb(_gpkg_wkb(row[gi])))
            props.append({n: v for n, v in zip(names, row) if n != col and not isinstance(v, bytes)})
    finally:
        con.close()
    crs = wkt[0] if wkt and wkt[0] not in (None, "undefined") else f"EPSG:{srs}"
    return geoms, props, crs


def read(path: str | Path, bbox: Optional[tuple] = None, max_features: int = 200_000) -> dict:
    """GeoJSON FeatureCollection in WGS84, keeping only features that touch bbox (lon/lat) when given."""
    from shapely.geometry import box, mapping, shape

    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)
            shps = sorted(Path(tmp).rglob("*.shp"))
            gpkgs = sorted(Path(tmp).rglob("*.gpkg"))
            if shps:
                geoms, props, crs = _shapefile(shps[0])
            elif gpkgs:
                geoms, props, crs = _geopackage(gpkgs[0])
            else:
                raise ValueError("the zip holds no shapefile or GeoPackage")
    elif suf == ".shp":
        geoms, props, crs = _shapefile(path)
    elif suf == ".gpkg":
        geoms, props, crs = _geopackage(path)
    elif suf in (".geojson", ".json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        feats = data["features"] if data.get("type") == "FeatureCollection" else [data]
        geoms = [shape(f["geometry"]) for f in feats if f.get("geometry")]
        props = [f.get("properties") or {} for f in feats if f.get("geometry")]
        name = ((data.get("crs") or {}).get("properties") or {}).get("name")
        crs = name or "EPSG:4326"
    else:
        raise ValueError(f"unsupported file type {suf}: use a zipped shapefile, .shp, .gpkg or .geojson")
    if crs is None:
        raise ValueError("the shapefile has no .prj, so its coordinate system is unknown")
    geoms = _to_wgs84(geoms, crs)
    clip = box(*bbox) if bbox else None
    out = []
    for g, pr in zip(geoms, props):
        if clip is not None and not g.intersects(clip):
            continue
        out.append({"type": "Feature", "geometry": json.loads(json.dumps(mapping(g))),
                    "properties": {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
                                   for k, v in pr.items()}})
        if len(out) >= max_features:
            break
    return {"type": "FeatureCollection", "features": out}
