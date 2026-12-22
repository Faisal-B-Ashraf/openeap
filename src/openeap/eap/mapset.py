"""The map set for the EAP: map sheets (PDF, and PNG for the Word document), the GIS layers behind them
(GeoJSON, WGS84), an interactive web map, and a QGIS project with the layers styled.

The flood on the maps is the HEC-RAS inundation boundary for each scenario once the results are imported
(ras_results_dir). Before that, the research stage's screening corridor stands in, marked on every sheet
as a screening corridor and not an inundation map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from . import imagery as IM
from . import sheets as SH

SCENARIOS = {"sunny_day": "Sunny-day (fair weather) breach", "sdf": "Breach during the spillway design flood"}


def _fc(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


def _feature(geom: dict, **props) -> dict:
    return {"type": "Feature", "geometry": geom, "properties": props}


def parcels_for(run) -> tuple[Optional[dict], str, list[str]]:
    """Tax parcels for the maps: the engineer's county file if set, else what research pulled from a state
    service. (FeatureCollection or None, credit, problems)."""
    p, ev = run.project, run.evidence()
    problems = []
    if p.mapping.parcels_file:
        from . import gisfiles

        path = p.path(p.mapping.parcels_file)
        try:
            fl = ev.first("downstream.screening_flood") if ev is not None else None
            bbox = None
            if fl and fl.get("polygon"):
                from shapely.geometry import shape

                x0, y0, x1, y1 = shape(fl["polygon"]).bounds
                bbox = (x0 - 0.01, y0 - 0.01, x1 + 0.01, y1 + 0.01)
            return gisfiles.read(path, bbox), f"Parcels: {Path(path).name} (engineer-supplied)", problems
        except Exception as e:  # noqa: BLE001
            problems.append(f"parcels file {p.mapping.parcels_file}: {type(e).__name__}: {e}")
    if ev is not None:
        fs = ev.get("downstream.parcels")
        if fs and fs[-1].value and fs[-1].value.get("features"):
            return fs[-1].value, f"Parcels: {fs[-1].source}", problems
    return None, "", problems


def research_locations(ev, have: list[dict], near_ft: float = 300.0) -> list[dict]:
    """Downstream locations research found that the project does not list yet (not the same name, nor within
    near_ft of one it lists), so the maps show them before the engineer has reviewed the list."""
    import math

    found = (ev.first("downstream.locations") if ev is not None else None) or []
    names = {str(x.get("name", "")).strip().lower() for x in have}
    out = []
    for f in found:
        try:
            lon, lat = float(f["longitude"]), float(f["latitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if str(f.get("name", "")).strip().lower() in names:
            continue
        kx = 364_000.0 * math.cos(math.radians(lat))
        if any(math.hypot((lon - x["longitude"]) * kx, (lat - x["latitude"]) * 364_000.0) < near_ft for x in have):
            continue
        loc = {k: f.get(k) for k in ("name", "kind", "latitude", "longitude", "river_mile", "count", "population", "note")}
        loc["from_research"] = True
        out.append(loc)
    return out


def collect_layers(run, scenario: str) -> SH.Layers:
    from ..research.downstream import corridor_polygon

    p, ev, d = run.project, run.evidence(), run.project.dam
    R = run.cache.get("ras")
    line = (ev.first("watershed.downstream_flowline") if ev is not None else None) or [[d.longitude, d.latitude]]
    floods, labels, screening = {}, dict(SCENARIOS), False
    if R is not None and R.inundation:
        for sid in SCENARIOS:
            if sid in R.inundation:
                floods[sid] = R.inundation[sid]
    if not floods and ev is not None:
        fl = ev.first("downstream.screening_flood")
        if fl:
            floods = {"screening": corridor_polygon(fl)}
            labels["screening"] = ("Screening corridor from lidar (flood-day envelope): where to look, "
                                   "not where it floods")
            screening = True
    if len(line) < 2:  # no NHDPlus flow path (research not run): the dam, then the places by river mile, then the
        # far end of the flood
        pts = [[d.longitude, d.latitude]] + [[s.longitude, s.latitude] for s in
                                              sorted(p.downstream, key=lambda s: s.river_mile or 0) if s.river_mile]
        geoms = [g for v in floods.values() for g in SH._geoms(v)]
        if geoms:
            import numpy as np

            xy = np.vstack([np.asarray(part.exterior.coords) for g in geoms for part in getattr(g, "geoms", [g])])
            far = xy[np.argmax(np.hypot(xy[:, 0] - d.longitude, (xy[:, 1] - d.latitude) / 0.78))]
            pts.append([float(far[0]), float(far[1])])
        line = pts if len(pts) >= 2 else [[d.longitude, d.latitude], [d.longitude, d.latitude - 0.01]]
    res = {r["structure"]: r for r in (R.structures if R else []) if r["scenario"] == scenario}
    locs = []
    for s in p.downstream:
        loc = s.model_dump()
        if s.name in res:
            loc["result"] = res[s.name]
        locs.append(loc)
    locs += research_locations(ev, locs)
    bpts = (ev.first("downstream.building_points") if ev is not None else None) or []
    parcels, _, _ = parcels_for(run)
    return SH.Layers(line=line, floods=floods, flood_labels=labels, locations=locs, buildings=bpts,
                     parcels=parcels, screening=screening, synthetic=bool(R and R.meta.get("synthetic")))


def write_layers(outdir: Path, layers: SH.Layers, sheets: list[SH.Sheet], dam) -> dict[str, Path]:
    """GeoJSON layers (WGS84) for the web map and QGIS."""
    from shapely.geometry import mapping

    ldir = outdir / "layers"
    ldir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    def put(name: str, fc: dict) -> None:
        path = ldir / f"{name}.geojson"
        path.write_text(json.dumps(fc))
        out[name] = path

    for sid, g in layers.floods.items():
        geoms = SH._geoms(g)
        put(f"flood_{sid}", _fc([_feature(json.loads(json.dumps(mapping(x))), scenario=sid,
                                          label=layers.flood_labels.get(sid, sid)) for x in geoms]))
    put("flow_path", _fc([_feature({"type": "LineString", "coordinates": layers.line}, name="NHDPlus flow path")]))
    put("dam", _fc([_feature({"type": "Point", "coordinates": [dam.longitude, dam.latitude]}, name=dam.name,
                             nid=dam.nid_id)]))
    put("locations", _fc([_feature({"type": "Point", "coordinates": [x["longitude"], x["latitude"]]},
                                   name=x["name"], kind=x.get("kind"), river_mile=x.get("river_mile"),
                                   count=x.get("count"), population=x.get("population"), note=x.get("note"),
                                   reviewed=not x.get("from_research"),
                                   max_depth_ft=(x.get("result") or {}).get("max_depth_ft"),
                                   arrival_hr=(x.get("result") or {}).get("arrival_hr"))
                          for x in layers.locations]))
    if layers.buildings:
        put("buildings", _fc([_feature({"type": "Point", "coordinates": [b["lon"], b["lat"]]},
                                       **{k: b.get(k) for k in ("occ", "pop", "addr", "river_mile", "depth_ft")})
                              for b in layers.buildings]))
    if layers.parcels:
        put("parcels", layers.parcels)
    put("sheets", _fc([_feature({"type": "Polygon", "coordinates": [s.corners()]}, sheet=s.number, kind=s.kind,
                                scale_ft_per_in=s.scale, orientation=s.orient, rm_from=s.rm_from, rm_to=s.rm_to,
                                why=s.why) for s in sheets]))
    return out


def build_maps(run, imagery_getter=None) -> dict[str, Any]:
    """Everything under out/maps; returns {scenario: {"pdf", "images"}, "sheets", "layers", "web", "qgis",
    "problems", "is_screening"}."""
    p, d = run.project, run.project.dam
    mdir = run.outdir / "maps"
    mdir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    base = collect_layers(run, "sunny_day")
    if not base.floods:
        return {"problems": ["no flood boundary: no HEC-RAS results and no screening corridor"], "sheets": [],
                "is_screening": True}
    all_floods = [g for v in base.floods.values() for g in SH._geoms(v)]
    labels = [(x["longitude"], x["latitude"]) for x in base.locations]
    plan = SH.plan(base.line, all_floods, labels, (d.longitude, d.latitude), SH.Settings.from_project(p))
    credits: dict[str, str] = {}
    fetched: dict[tuple, tuple] = {}

    def fetch(req):
        bbox, w, h = req
        state = d.state if p.mapping.imagery == "auto" else None
        kw = {"getter": imagery_getter} if imagery_getter else {}
        img, credit, probs = IM.fetch(bbox, w, h, state, mdir / "cache", **kw)
        problems.extend(probs)
        return img, credit

    def imagery(bbox, w, h):
        if p.mapping.imagery == "none" or (run.offline and imagery_getter is None):
            return None, ""
        key = (tuple(bbox), w, h)
        if key not in fetched:
            fetched[key] = fetch(key)
        img, credit = fetched[key]
        if credit:
            credits[credit] = credit
        return img, credit

    if not (p.mapping.imagery == "none" or (run.offline and imagery_getter is None)):
        # every sheet's imagery at once, a few at a time: the services take 10 to 60 s per sheet
        from concurrent.futures import ThreadPoolExecutor

        reqs = list({(tuple(b), w, h) for b, w, h in (s.imagery_request() for s in plan)})
        with ThreadPoolExecutor(max_workers=4) as pool:
            for key, res in zip(reqs, pool.map(fetch, reqs)):
                fetched[key] = res

    _, parcel_credit, pprob = parcels_for(run)
    problems += pprob
    meta = {"dam": d.name, "nid": d.nid_id, "dam_lonlat": (d.longitude, d.latitude), "parcel_credit": parcel_credit}
    out: dict[str, Any] = {"sheets": plan, "is_screening": base.screening}
    sids = list(base.floods) if base.screening else [s for s in SCENARIOS if s in base.floods]
    for sid in sids:
        lay = base if sid == "sunny_day" or base.screening else collect_layers(run, sid)
        imgs = SH.write_pdf(mdir / f"inundation_{sid}.pdf", plan, lay, sid, meta, imagery,
                            run.outdir / "figures" / "sheets")
        out[sid] = {"pdf": mdir / f"inundation_{sid}.pdf", "images": imgs}
    out["layers"] = write_layers(mdir, base, plan, d)
    from . import qgis, webmap

    out["web"] = webmap.write(mdir / "interactive_map.html", out["layers"], d, base.screening)
    out["qgis"] = qgis.write(mdir / "openeap_maps.qgs", out["layers"], d)
    out["problems"] = sorted(set(problems))
    out["credits"] = sorted(credits)
    return out
