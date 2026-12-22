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

import numpy as np

from . import imagery as IM
from . import sheets as SH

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


def clean_limit(geom, line: list, close_ft: float = 25.0, island_sqft: float = 20_000.0,
                near_ft: float = 150.0) -> tuple[Any, list[str]]:
    """Tidy a RAS Mapper limit the conservative way: close dry gaps under close_ft, fill dry islands smaller
    than island_sqft, and drop ponds that do not reach the flow path. (shapely geometry in lon/lat, notes)."""
    import shapely
    from shapely.geometry import LineString, MultiPolygon, Polygon

    from ..research.downstream import Frame

    c = geom.centroid
    fr = Frame(c.x, c.y)
    loc = shapely.transform(geom, lambda xy: fr.xy(xy))
    path = LineString(fr.xy(line)) if len(line) >= 2 else None
    closed = loc.buffer(close_ft / 2.0, join_style="round").buffer(-close_ft / 2.0, join_style="round")
    closed = closed.union(loc)  # closing never takes wet ground away
    parts = list(getattr(closed, "geoms", [closed]))
    keep, dropped, holes_filled = [], 0.0, 0
    for g in parts:
        if path is not None and g.distance(path) > near_ft and len(parts) > 1:
            dropped += g.area
            continue
        holes = [h for h in g.interiors if Polygon(h).area >= island_sqft]
        holes_filled += len(g.interiors) - len(holes)
        keep.append(Polygon(g.exterior, holes))
    if not keep:  # nothing touches the flow path (a different line?): keep it all rather than lose the limit
        keep, dropped = parts, 0.0
    out = keep[0] if len(keep) == 1 else MultiPolygon(keep)
    notes = []
    if dropped:
        notes.append(f"dropped ponds not connected to the flow path ({dropped / 43560:.1f} ac)")
    if holes_filled:
        notes.append(f"filled {holes_filled} dry islands under {island_sqft / 43560:.2f} ac")
    gain = (out.area - loc.area) / 43560
    if gain > 0.05:
        notes.append(f"closed dry gaps under {close_ft:g} ft (+{gain:.1f} ac)")
    return shapely.transform(out, lambda xy: fr.lonlat(xy)), notes


def collect_layers(run, scenario: str = "") -> SH.Layers:
    """Everything the sheets draw. With HEC-RAS results: every limit the regulator's rule asks for
    (eap/scenarios.py), cleaned; without: the research stage's screening corridor."""
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    from ..research.downstream import corridor_polygon
    from .scenarios import rule_for, scenario as scen

    p, ev, d = run.project, run.evidence(), run.project.dam
    R = run.cache.get("ras")
    rule = rule_for(p)
    line = (ev.first("watershed.downstream_flowline") if ev is not None else None) or [[d.longitude, d.latitude]]
    floods, labels, screening, notes = {}, {}, False, []
    styles = {}
    if R is not None and R.inundation:
        for sid, gj in R.inundation.items():
            geoms = SH._geoms(gj)
            if not geoms:
                continue
            g, nt = clean_limit(unary_union(geoms), line)
            floods[sid] = mapping(g)
            sc = scen(sid)
            labels[sid] = sc["legend"]
            styles[sid] = {"color": sc["color"], "style": sc["style"], "short": sc["label"]}
            if nt:
                notes.append(f"{sc['label']} limit: " + "; ".join(nt))
    if not floods and ev is not None:
        fl = ev.first("downstream.screening_flood")
        if fl:
            floods = {"screening": corridor_polygon(fl)}
            labels["screening"] = ("Screening corridor from lidar (flood-day envelope): where to look, "
                                   "not where it floods")
            screening = True
    want = rule.required + (rule.optional if p.mapping.print_optional else [])
    printed = [] if screening else [sid for sid in want if sid in floods]
    # the largest limit first (its tint goes underneath), then the others
    from shapely.geometry import shape

    printed.sort(key=lambda sid: -shape(floods[sid]).area)
    if not screening and rule.merge and len(printed) >= 2:  # limits that are the same at map scale: one line
        a, b = printed[0], printed[1]
        ga, gb = shape(floods[a]), shape(floods[b])
        if ga.symmetric_difference(gb).area <= 0.02 * ga.union(gb).area:
            labels[a] = labels[a].replace(" LIMIT", "") + " & " + labels[b]
            notes.append(f"{scen(a)['label']} and {scen(b)['label']} limits differ by under 2% of their area and are "
                         f"shown as one line ({rule.merge})")
            printed.remove(b)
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
    res: dict[str, dict] = {}
    for r in (R.structures if R else []):
        res.setdefault(r["structure"], {})[r["scenario"]] = r
    locs = []
    for s in p.downstream:
        loc = s.model_dump()
        loc["results"] = res.get(s.name, {})
        locs.append(loc)
    locs += research_locations(ev, locs)
    bpts = [dict(b) for b in ((ev.first("downstream.building_points") if ev is not None else None) or [])]
    breach = [shape(floods[sid]) for sid in printed if sid != "sdf_no_breach"]
    if breach and bpts:  # impacted structures: inside a breach limit (FEMA points sit inside the footprint)
        import shapely

        zone = unary_union(breach)
        shapely.prepare(zone)
        for b in bpts:
            b["impacted"] = bool(zone.covers(shapely.Point(b["lon"], b["lat"])))
    parcels, _, _ = parcels_for(run)
    lay = SH.Layers(line=line, floods=floods, flood_labels=labels, locations=locs, buildings=bpts,
                    parcels=parcels, screening=screening, synthetic=bool(R and R.meta.get("synthetic")),
                    printed=printed, limit_style=styles, notes=notes)
    lay.rule_line = f"Limits required by {rule.source.split(',')[0]}, {rule.class_name} dam"
    return lay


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
                                          label=layers.flood_labels.get(sid, sid),
                                          printed=sid in layers.printed or layers.screening) for x in geoms]))
    put("flow_path", _fc([_feature({"type": "LineString", "coordinates": layers.line}, name="NHDPlus flow path")]))
    put("dam", _fc([_feature({"type": "Point", "coordinates": [dam.longitude, dam.latitude]}, name=dam.name,
                             nid=dam.nid_id)]))
    put("locations", _fc([_feature({"type": "Point", "coordinates": [x["longitude"], x["latitude"]]},
                                   name=x["name"], kind=x.get("kind"), river_mile=x.get("river_mile"),
                                   count=x.get("count"), population=x.get("population"), note=x.get("note"),
                                   reviewed=not x.get("from_research"),
                                   **{f"{k}_{sid}": r.get(k) for sid, r in (x.get("results") or {}).items()
                                      for k in ("max_depth_ft", "arrival_hr", "peak_hr")})
                          for x in layers.locations]))
    if layers.buildings:
        put("buildings", _fc([_feature({"type": "Point", "coordinates": [b["lon"], b["lat"]]},
                                       **{k: b.get(k) for k in ("occ", "pop", "addr", "river_mile", "depth_ft", "impacted")})
                              for b in layers.buildings]))
    if layers.parcels:
        put("parcels", layers.parcels)
    put("sheets", _fc([_feature({"type": "Polygon", "coordinates": [s.corners()]}, sheet=s.number, kind=s.kind,
                                scale_ft_per_in=s.scale, orientation=s.orient, rm_from=s.rm_from, rm_to=s.rm_to,
                                why=s.why) for s in sheets]))
    return out


def write_gis(gdir: Path, layers: SH.Layers, project) -> list[Path]:
    """The limits as shapefiles in the projection the regulator asks for (NY: UTM zone 18, NAD83), else the dam's
    UTM zone (NAD83). Elevations stay on the project datum; NAVD88 where the project datum is tied to it."""
    import shapefile
    import shapely
    from pyproj import CRS, Transformer
    from shapely.geometry import shape

    from .scenarios import rule_for

    rule = rule_for(project)
    d = project.dam
    epsg = int(rule.gis.get("epsg") or (26900 + int((d.longitude + 180) // 6) + 1))
    crs = CRS.from_epsg(epsg)
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    gdir.mkdir(parents=True, exist_ok=True)
    out = []
    for sid, gj in layers.floods.items():
        g = shapely.transform(shape(gj), lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        base = gdir / f"{sid}_limit"
        with shapefile.Writer(str(base), shapeType=shapefile.POLYGON) as w:
            w.field("SCENARIO", "C", 20)
            w.field("LEGEND", "C", 60)
            w.field("AREA_AC", "N", 12, 2)
            for part in getattr(g, "geoms", [g]):
                rings = [list(part.exterior.coords)[::-1] if part.exterior.is_ccw else list(part.exterior.coords)]
                rings += [list(h.coords) if h.is_ccw else list(h.coords)[::-1] for h in part.interiors]
                w.poly(rings)
                w.record(sid, layers.flood_labels.get(sid, sid)[:60], round(part.area / 4046.8564, 2))
        (gdir / f"{sid}_limit.prj").write_text(crs.to_wkt("WKT1_ESRI"))
        out += [base.with_suffix(x) for x in (".shp", ".shx", ".dbf", ".prj")]
    (gdir / "README.txt").write_text(
        f"Inundation limits for {d.name}, one shapefile per scenario, {crs.name} (EPSG:{epsg}), units "
        f"{crs.axis_info[0].unit_name}. " + (rule.gis.get("note", "") or "") + "\n")
    return out


def build_maps(run, imagery_getter=None) -> dict[str, Any]:
    """Everything under out/maps. One sheet set carries every limit the regulator requires (inundation_maps.pdf),
    or the screening corridor before there are HEC-RAS results (inundation_screening.pdf). Returns {"set": {"pdf",
    "images"}, "limits", "printed", "sheets", "layers", "gis", "web", "qgis", "notes", "problems", "credits",
    "is_screening"}."""
    p, d = run.project, run.project.dam
    mdir = run.outdir / "maps"
    mdir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    base = collect_layers(run)
    if not base.floods:
        return {"problems": ["no flood boundary: no HEC-RAS results and no screening corridor"], "sheets": [],
                "is_screening": True}
    shown = list(base.floods) if base.screening else (base.printed or list(base.floods))
    all_floods = [g for sid in shown for g in SH._geoms(base.floods[sid])]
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
    out: dict[str, Any] = {"sheets": plan, "is_screening": base.screening, "limits": sorted(base.floods),
                           "printed": list(base.printed), "notes": list(base.notes)}
    name = "screening" if base.screening else "maps"
    for old in [*mdir.glob("inundation_*.pdf"), *(run.outdir / "figures" / "sheets").glob("*.jpg")]:
        old.unlink()  # sets from earlier runs (scenario names change with the rule)
    imgs = SH.write_pdf(mdir / f"inundation_{name}.pdf", plan, base, "screening" if base.screening else "", meta,
                        imagery, run.outdir / "figures" / "sheets", stem=name)
    out["set"] = {"pdf": mdir / f"inundation_{name}.pdf", "images": imgs}
    out["layers"] = write_layers(mdir, base, plan, d)
    if not base.screening:
        out["gis"] = write_gis(mdir / "gis", base, run.project)
    from . import qgis, webmap

    out["web"] = webmap.write(mdir / "interactive_map.html", out["layers"], d, base.screening)
    out["qgis"] = qgis.write(mdir / "openeap_maps.qgs", out["layers"], d)
    out["problems"] = sorted(set(problems))
    out["credits"] = sorted(credits)
    return out
