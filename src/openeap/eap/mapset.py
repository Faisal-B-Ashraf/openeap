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

from .. import net, progress
from ..computer import awake
from ..hec import large_river, other_dams_results, river_end
from ..plain import read_kept, take_away, write_text
from ..research import overland
from . import imagery as IM
from . import impacts as IP
from . import kept_sheets as KS
from . import limits as LM
from . import sheets as SH

OVER = {"ground": "the ground at the stream, not the road", "streambed": "the streambed, not the road"}  # what the depth at a road's crossing is counted from (structures.csv)


def _fc(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


def _feature(geom: dict, **props) -> dict:
    return {"type": "Feature", "geometry": geom, "properties": props}


def own_end(run) -> list:
    """Where OpenEAP's own model ends: its last cross section or the lower edge of its 2D area (lon/lat)."""
    from ..hec.ras_scene import folder

    f = folder(run) / "layout.geojson"
    parts = json.loads(f.read_text(encoding="utf-8"))["features"] if f.is_file() else []
    line = next((x["geometry"]["coordinates"] for x in parts if x["properties"].get("name") == "Downstream end"), [])
    # a cross section can have bends. The flood between two of them is drawn from end to end, so there its limits stop on the straight line
    return [line[0], line[-1]] if line and any(str(x["properties"].get("name")).startswith("Cross section") for x in parts) else line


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


def retry_parcels(run) -> None:
    """Ask the state's parcel service again if it did not answer when research ran, and keep what it returns."""
    from ..research import collect as RC
    from ..research import downstream as DS
    from ..research import sources as S

    p, d, ev = run.project, run.project.dam, run.evidence()
    st = (ev.first("downstream.parcels_status") or {}) if ev is not None else {}
    flood = ev.first("downstream.screening_flood") if ev is not None else None
    line = ev.first("watershed.downstream_flowline") if ev is not None else None
    if run.offline or p.mapping.parcels_file or not st.get("service") or st.get("covered") is not None or not (flood and line):
        return
    pc = DS.parcels(S.Http(timeout=30.0, retries=0), DS.Corridor(flood, line, d.longitude, d.latitude), flood, d.state)
    if pc["covered"] is not None:
        RC.record_parcels(ev, pc, d)
        ev.save()


def flood_outside_ac(run) -> float:
    """Acres of the HEC-RAS flood outside the area where research looked up the buildings; 0 without HEC-RAS results or research."""
    import shapely
    from shapely.geometry import shape

    from ..research import access as AC
    from ..research.downstream import Frame

    ev = run.evidence()
    zone = (ev.first("downstream.footprints") or {}).get("zone") if ev is not None else None
    limits = AC.ras_limits(run.project) if zone else []
    if not limits:
        return 0.0
    fr = Frame(run.project.dam.longitude, run.project.dam.latitude)
    xy = lambda g: shapely.transform(g, fr.xy).buffer(0)  # noqa: E731
    return float(xy(shapely.union_all(limits)).difference(xy(shape(zone))).area) / 43_560.0


def fetch_buildings_again(run, layers) -> bool:
    """Look up the buildings and roads once more when the HEC-RAS flood reaches past the area they were looked up in. True when there are new ones."""
    from ..research import access as AC
    from ..research import collect as RC
    from ..research import sources as S

    ev, imp = run.evidence(), layers.impacts
    if run.offline or layers.screening or ev is None or imp is None or imp.uncovered_ac < 1.0 or not AC.ras_limits(run.project):
        return False
    say = progress.of(run.say)
    say.start("map_buildings")
    say(f"The flood covers {imp.uncovered_ac:,.0f} acres where buildings have not been looked up yet; fetching them")
    keys, had = ("downstream.road_network", "downstream.footprints"), list(ev.facts)
    ev.facts = [f for f in had if f.key not in keys]
    kept = Path(ev.path).parent / RC.SAMPLES_FILE
    samples = read_kept(kept, {})
    try:
        RC.homes_and_access(run.project, ev, S.Http(timeout=30.0), samples=samples)
    except Exception as e:  # noqa: BLE001 - the gate still says what is missing
        ev.facts = had
        say(f"The buildings could not be fetched: {net.in_words(e)}")
        return False
    if samples:
        write_text(kept, json.dumps(samples))
    ev.save()
    return True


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


def fixed_places(ev) -> tuple[list, list]:
    """The buildings and streets that the clean-up of a limit must not change (lon/lat): footprints where research fetched them,
    else FEMA's points."""
    import shapely
    from shapely.geometry import shape

    from ..research import access as AC

    data = AC.load(ev)
    if data is None:
        pts = (ev.first("downstream.building_points") if ev is not None else None) or []
        return [shapely.Point(b["lon"], b["lat"]).buffer(20.0 / 364_000.0) for b in pts], []
    return [shape(f["geometry"]) for f in data["footprints"]], [shapely.LineString(r["coords"]) for r in data["roads"] if len(r["coords"]) > 1]


def impacts_for(run, floods: dict[str, Any], line: list, parcels: Optional[dict], points: list[dict],
                screening: bool) -> Optional[IP.Impacts]:
    """Impacted and cut-off properties (eap/impacts.py), or None when research has not fetched the footprints."""
    import shapely
    from shapely.geometry import shape

    from ..research import access as AC
    from ..research.downstream import EDGE_MARGIN_FT

    p, d = run.project, run.project.dam
    data = AC.load(run.evidence())
    if data is None:
        return None
    limits = {sid: shape(g) for sid, g in floods.items()}
    feet = data["footprints"]
    if screening and feet:
        # the corridor carries a margin, so a building in it is impacted only where research found its ground under the
        # screening water surface; one on high ground is dry, and only its access is judged
        g = np.array([shape(f["geometry"]) for f in feet], dtype=object)
        inside = shapely.intersects(g, shapely.union_all(list(limits.values())))
        low = np.zeros(len(g), bool)
        if points:
            i, _ = shapely.STRtree(shapely.points([(b["lon"], b["lat"]) for b in points])).query(
                g, predicate="dwithin", distance=20.0 / 364_000.0)
            low[i] = True
        feet = [{**f, "above": bool(a and not b)} for f, a, b in zip(feet, inside, low)]
    return IP.assess(feet, limits, data["roads"], data["area"], parcels, line, (d.longitude, d.latitude),
                     [c.model_dump() for c in p.mapping.access_checks], screening, data.get("zone"),
                     edge_ft=EDGE_MARGIN_FT if screening else 0.0, high_roads=data["high"] if screening else None)


def other_dams(run) -> list[dict]:
    """The sizeable dams on the river (cascade.py) for the maps, each with what happens to it in the flood."""
    from .. import cascade as C

    words = {"fails": "fails too", "holds": "taken to hold", "ask": "cascade not decided", "no_data": "not screened"}
    out = []
    for r in C.rows(run.project, run.evidence()):
        if r["state"] == "small" or r.get("latitude") is None or r.get("longitude") is None:
            continue
        out.append({"key": r["key"], "name": r.get("name") or r["key"], "nid_id": r.get("nid_id"), "lon": float(r["longitude"]),
                    "lat": float(r["latitude"]), "river_mile": r.get("river_mile"), "position": r["position"],
                    "fails": r["state"] == "fails", "status": words[r["state"]]})
    return out


def cascade_line(run, screening: bool) -> str:
    """What the flood on the maps says about cascade failures, or ''. The corridor and the HEC-RAS runs each know
    which failures they were computed with."""
    from .. import cascade as C

    ev = run.evidence()
    if screening:
        names = [c["name"] for c in ((ev.first("downstream.screening_flood") or {}).get("cascade") or [])]
    else:
        known = {r["key"]: r.get("name") or r["key"] for r in C.rows(run.project, ev)}
        R = run.cache.get("ras")
        if R is not None and R.other_dams:
            return other_dams_results.includes(R.other_dams, known, R.scenarios)
        names = [known.get(str(k), str(k)) for k in ((R.meta if R else {}).get("cascade_dams") or [])]
    return f"Includes the cascade failure of {' and '.join(names)}." if names else ""


def collect_layers(run, scenario: str = "") -> SH.Layers:
    """Everything the sheets draw. With HEC-RAS results: every limit the regulator's rule asks for
    (eap/scenarios.py), cleaned; without: the research stage's screening corridor."""
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    from ..research.downstream import corridor_polygon
    from .scenarios import rule_for
    from .scenarios import scenario as scen

    p, ev, d = run.project, run.evidence(), run.project.dam
    R = run.cache.get("ras")
    rule = rule_for(p)
    line = (ev.first("watershed.downstream_flowline") if ev is not None else None) or [[d.longitude, d.latitude]]
    floods, labels, screening, notes, changes = {}, {}, False, [], {}
    styles = {}
    if R is not None and R.inundation:
        homes, streets = fixed_places(ev)
        m = p.mapping
        for sid, gj in R.inundation.items():
            geoms = SH._geoms(gj)
            if not geoms:
                continue
            said = [f for f in gj.get("features", []) if "from_river" in (f.get("properties") or {})]  # OpenEAP's own runs know which water is the river's
            river = [g for f in said if f["properties"]["from_river"] for q in SH._geoms(f["geometry"]) for g in getattr(q, "geoms", [q])]
            cl = LM.clean_limit(unary_union(geoms), line, homes, streets, m.gap_ft, m.patch_ac, m.island_ac, fed=river if said else None)
            floods[sid], changes[sid] = mapping(cl.geom), cl.changes
            sc = scen(sid)
            labels[sid] = sc["legend"]
            styles[sid] = {"color": sc["color"], "style": sc["style"], "short": sc["label"]}
            if cl.notes:
                notes.append(f"{sc['label']} limit: " + "; ".join(cl.notes))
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
    judged = {k: v for k, v in floods.items() if screening or k in rule.all or k in printed}
    imp = impacts_for(run, judged, line, parcels, bpts, screening) if judged else None
    lay = SH.Layers(line=line, floods=floods, flood_labels=labels, locations=locs, buildings=bpts,
                    parcels=parcels, screening=screening, synthetic=bool(R and R.meta.get("synthetic")),
                    printed=printed, limit_style=styles, notes=notes, impacts=imp, limit_changes=changes)
    if R is not None and not screening:
        from ..research.reservoir import offset
        from . import sections as XS
        from ..hec import road_report
        from ..hec.level import NAMES, VALIDATED, short
        from .words import validated

        lay.level = short(str(run.record.get("ras.model_level") or "")) if R.meta.get("run_by") == "OpenEAP" else ""
        lay.confirmed = not (R.meta.get("run_by") == "OpenEAP" and "not validated" in validated(run) and not lay.level.startswith(NAMES[VALIDATED]))
        off = offset(run)
        breaches = [sid for sid in want if sid in R.scenarios and sid != "sdf_no_breach"]
        lay.section_names = {sid: scen(sid)["label"].removesuffix(" breach") for sid in breaches}
        lay.sections = XS.collect(R, breaches, off)
        lay.end_line = own_end(run) if R.meta.get("run_by") == "OpenEAP" and not p.ras_results_dir else []
        ends_at = lambda least_ft: SH.limits_end(line, [floods[sid] for sid in breaches if sid in floods], (d.longitude, d.latitude), least_ft)  # noqa: E731
        lay.model_end, mouth = ends_at(1000.0), river_end.of(run)
        if not lay.model_end and mouth is not None and mouth.water and mouth.ends(ends_at(0.0)):  # the map of the river ends here too
            lay.model_end = ends_at(0.0)
        big, reach = large_river.of(run) if lay.model_end else None, max((float(r["river_mile"]) for sid in breaches for r in R.scenarios[sid]), default=0.0)
        if big is not None and big.ends(lay.model_end):
            lay.end_river = big.name
            lay.notes.append(f"The limits end at river mile {lay.model_end:.1f}, where the stream runs into {big.name}, which has room for the flood")
        elif lay.model_end and mouth is not None and mouth.water and mouth.ends(lay.model_end):
            lay.end_river = mouth.water
            held = mouth.level_ft is not None and (p.models.ras or {}).get("outlet", "level") == "level"
            lay.notes.append(f"The limits end at river mile {lay.model_end:.1f}, where the river {mouth.says}"
                             + (f". The model holds {('it' if mouth.wide_ft else 'the sea') + ' at high tide' if mouth.sea else f'the water there at {mouth.level_ft:,.1f} ft' if mouth.takes_all else 'the lake at its ordinary high water mark'}" if held else ""))
        elif lay.model_end and reach - lay.model_end > max(road_report.SHORT_MI, 0.05 * reach):  # the limits end inside the model
            inside = road_report.ends_inside(R, breaches)
            if inside is not None and inside.road is not None and inside.wet - road_report.SHORT_MI <= lay.model_end <= inside.dry + road_report.SHORT_MI:
                lay.end_road = inside.road["road"]
                lay.notes.append(f"The limits end at river mile {lay.model_end:.1f}, where {lay.end_road} holds the flood back. The HEC-RAS model has this road blocked, and goes on to river mile {reach:.1f}. Where the road's bridge or "
                                 "culvert stays open, the flood goes on down the river. HEC-RAS can run it both ways")
            else:
                lay.notes.append(f"The limits end at river mile {lay.model_end:.1f}. The HEC-RAS model goes on to river mile {reach:.1f}, but further down its flood is too shallow or too narrow to be drawn")
        elif lay.model_end:
            lay.notes.append(f"The limits end at river mile {lay.model_end:.1f} because the HEC-RAS model ends there. The flood goes on down the river")
        if ev is not None and (said := over_land((ev.first("downstream.overland") or {}).get("stretches"), lay.model_end)):
            lay.notes.append(said)
        if not (lay.end_river or lay.end_road) and reach - lay.model_end > max(road_report.SHORT_MI, 0.05 * reach):
            lay.model_end = 0.0  # the flood ends there, not the model: nothing to mark on the sheets
        lay.goes_on = SH.open_ends(R.goes_on, printed)
        if lay.goes_on:
            miles = sorted({f"{x['river_mile']:.1f}" for x in lay.goes_on}, key=float)
            lay.notes.append(f"Beside river mile {', '.join(miles[:6])}{' and others' if len(miles) > 6 else ''} the limits end at a dark dashed line because the HEC-RAS model ends there. The flood goes on past it")
    lay.dams = other_dams(run)
    lay.cascade_line = cascade_line(run, screening)
    if lay.cascade_line:
        lay.notes.append(lay.cascade_line.rstrip("."))
    lay.rule_line = f"Limits required by {rule.source.split(',')[0]}, {rule.class_name} dam"
    return lay


def over_land(stretches: Optional[list[dict]], end: Optional[float]) -> str:
    """What the maps say where the flood's way is no mapped stream (research.overland). end: the river mile where the model ends."""
    ways = [f"{x['from_mile']:.1f} and {min(x['to_mile'], end or x['to_mile']):.1f}" for x in overland.far(stretches) if not end or x["from_mile"] < end]
    return f"The national map has no stream between river mile {' and between '.join(ways)}. The flood's way there comes from the lowest ground in the lidar" if ways else ""


def case_names(cases: list[str]) -> str:
    from .scenarios import scenario

    return " and ".join("screening corridor" if c == "screening" else scenario(c)["label"] for c in cases)


def property_row(r: dict) -> dict:
    """A property's attributes for the GIS layers, the CSV and the web map."""
    return {"status": IP.STATUS_LABEL[r["status"]], "address": r["address"] or None, "city": r["city"] or None,
            "road": r["road"] or None, "parcel": "; ".join(r["parcels"]) or None, "case": case_names(r["cases"]),
            "buildings_on_property": r["buildings"], "buildings_impacted": r["impacted"],
            "buildings_cut_off": r["cut_off"], "surrounded_by_water": r["surrounded"] or None,
            "why_no_access": "; ".join(r["why"]) or None, "use": ", ".join(r["use"]), "people_est": r["people"],
            "river_mile": r["river_mile"], "sheets": r.get("sheets") or None}


def write_property_table(path: Path, imp: IP.Impacts) -> Path:
    """The numbered properties as a CSV, then the dry buildings whose access is to be checked by hand."""
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = list(property_row(imp.properties[0])) if imp.properties else ["status"]
        w.writerow(["number", *cols, "latitude", "longitude"])
        for r in imp.properties:
            row = property_row(r)
            w.writerow([r["no"], *["" if row[c] is None else row[c] for c in cols], r["latitude"], r["longitude"]])
        for r in imp.review:
            row = {"status": "CHECK THE DRIVEWAY" if r["kind"] == "driveway" else "CHECK THE ROAD", "address": r["address"],
                   "road": r["road"], "case": case_names(r["cases"]),
                   "why_no_access": r["why"], "river_mile": r["river_mile"]}
            w.writerow(["", *[row.get(c, "") for c in cols], r["latitude"], r["longitude"]])
    return path


def _sheets_showing(plan: list[SH.Sheet], imp: IP.Impacts) -> None:
    """Which detail sheets show each property."""
    boxes = [(s.number, s.bbox()) for s in plan if s.kind == "detail"]
    for r in imp.properties:
        on = [str(n) for n, (x0, y0, x1, y1) in boxes if x0 < r["longitude"] < x1 and y0 < r["latitude"] < y1]
        r["sheets"] = ", ".join(on) or "index"


def write_layers(outdir: Path, layers: SH.Layers, sheets: list[SH.Sheet], dam) -> dict[str, Path]:
    """GeoJSON layers (WGS84) for the web map and QGIS."""
    from shapely.geometry import mapping

    ldir = outdir / "layers"
    ldir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    def put(name: str, fc: dict) -> None:
        path = ldir / f"{name}.geojson"
        write_text(path, json.dumps(fc))
        out[name] = path

    for sid, g in layers.floods.items():
        geoms = SH._geoms(g)
        put(f"flood_{sid}", _fc([_feature(json.loads(json.dumps(mapping(x))), scenario=sid,
                                          label=layers.flood_labels.get(sid, sid),
                                          printed=sid in layers.printed or layers.screening) for x in geoms]))
    take_away(ldir / "limit_changes.geojson")
    if any(layers.limit_changes.values()):
        put("limit_changes", _fc([_feature(json.loads(json.dumps(mapping(c["geometry"]))), limit=sid, what=c["what"], acres=c["acres"])
                                  for sid, cs in layers.limit_changes.items() for c in cs]))
    put("flow_path", _fc([_feature({"type": "LineString", "coordinates": layers.line}, name="NHDPlus flow path")]))
    take_away(ldir / "cross_sections.geojson")
    if layers.sections and layers.printed:
        from shapely.ops import unary_union

        from . import sections as XS

        wide = unary_union([g for sid in layers.printed if sid in layers.section_names for g in SH._geoms(layers.floods[sid])])
        if xs := XS.lines(layers.sections, layers.line, wide, layers.section_names, (dam.longitude, dam.latitude)):
            put("cross_sections", _fc(xs))
    take_away(ldir / "model_ends.geojson")
    if layers.goes_on:
        put("model_ends", _fc([_feature({"type": "LineString", "coordinates": x["line"]}, river_mile=x["river_mile"], depth_ft=x["depth_ft"], failure_adds_ft=x["adds_ft"],
                                           limit=case_names(x["limits"])) for x in layers.goes_on]))
    put("dam", _fc([_feature({"type": "Point", "coordinates": [dam.longitude, dam.latitude]}, name=dam.name,
                             nid=dam.nid_id)]))
    take_away(ldir / "other_dams.geojson")
    if layers.dams:
        put("other_dams", _fc([_feature({"type": "Point", "coordinates": [x["lon"], x["lat"]]}, name=x["name"],
                                        nid=x["nid_id"], river_mile=x["river_mile"], position=x["position"],
                                        in_this_flood=x["status"]) for x in layers.dams]))
    put("locations", _fc([_feature({"type": "Point", "coordinates": [x["longitude"], x["latitude"]]},
                                   name=x["name"], kind=x.get("kind"), river_mile=x.get("river_mile"),
                                   count=x.get("count"), population=x.get("population"), note=x.get("note"),
                                   reviewed=not x.get("from_research"),
                                   depth_is_over=next((OVER[r["over"]] for r in (x.get("results") or {}).values() if r.get("over") in OVER), None),
                                   **{f"{k}_{sid}": r.get(k) for sid, r in (x.get("results") or {}).items()
                                      for k in ("max_depth_ft", "arrival_hr", "peak_hr")})
                          for x in layers.locations]))
    if layers.buildings:
        put("buildings", _fc([_feature({"type": "Point", "coordinates": [b["lon"], b["lat"]]},
                                       **{k: b.get(k) for k in ("occ", "pop", "addr", "river_mile", "depth_ft", "impacted")})
                              for b in layers.buildings]))
    if layers.parcels:
        put("parcels", layers.parcels)
    imp = layers.impacts
    for old in ("properties", "structures", "roads_closed", "roads_cut_off", "access_check"):  # from an earlier run
        take_away(ldir / f"{old}.geojson")
    if imp is not None and imp.properties:
        put("properties", _fc([_feature(r["geometry"], number=r["no"], **property_row(r)) for r in imp.properties]))
        put("structures", _fc([_feature(b["geometry"], property=b["property"], status=b["status"],
                                        reached_by=case_names(b["cases"]) if b["status"] == "impacted" else None,
                                        surrounded=b["surrounded"] or None, why=b["why"] or None, use=b["occ"],
                                        people=b["pop"]) for b in imp.structures]))
    if imp is not None:
        for name, d_ in (("roads_closed", imp.roads_closed), ("roads_cut_off", imp.roads_cut)):
            if d_:
                put(name, _fc([_feature(g, limit=case_names([sid])) for sid, g in d_.items()]))
        if imp.review:
            put("access_check", _fc([_feature({"type": "Point", "coordinates": [r["longitude"], r["latitude"]]},
                                              name=r["address"] or None, road=r["road"] or None, use=r["occ"],
                                              check=r["why"], limit=case_names(r["cases"]), river_mile=r["river_mile"])
                                     for r in imp.review]))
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
        for ext in (".shp", ".shx", ".dbf"):  # pyshp adds to a table that exists instead of replacing it
            take_away(base.with_suffix(ext))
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

    def rings_of(g):
        rs = []
        for part in getattr(g, "geoms", [g]):
            rs.append(list(part.exterior.coords)[::-1] if part.exterior.is_ccw else list(part.exterior.coords))
            rs += [list(h.coords) if h.is_ccw else list(h.coords)[::-1] for h in part.interiors]
        return rs

    imp = layers.impacts
    for name, rows in (("impacted_properties", imp.properties if imp else []),
                       ("impacted_structures", imp.structures if imp else [])):
        for old in gdir.glob(f"{name}.*"):
            take_away(old)
        if not rows:
            continue
        with shapefile.Writer(str(gdir / name), shapeType=shapefile.POLYGON) as w:
            for f, kind, size, dec in (("NUMBER", "N", 6, 0), ("STATUS", "C", 40, 0), ("CASES", "C", 60, 0),
                                       ("ADDRESS", "C", 80, 0), ("PARCEL", "C", 60, 0), ("RIVER_MILE", "N", 8, 2),
                                       ("WHY", "C", 40, 0)):
                w.field(f, kind, size, dec)
            for r in rows:
                g = shapely.transform(shape(r["geometry"]), lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
                pr = r if "no" in r else imp.properties[r["property"] - 1]
                w.poly(rings_of(g))
                w.record(pr["no"], IP.STATUS_LABEL[r["status"]] if "no" in r else r["status"], case_names(r["cases"])[:60],
                         IP.where(pr)[:80], "; ".join(pr["parcels"])[:60], r["river_mile"],
                         (r["why"] if isinstance(r["why"], str) else "; ".join(r["why"]))[:40])
        (gdir / f"{name}.prj").write_text(crs.to_wkt("WKT1_ESRI"))
        out += [gdir / f"{name}{x}" for x in (".shp", ".shx", ".dbf", ".prj")]
    (gdir / "README.txt").write_text(
        f"Inundation limits for {d.name}, one shapefile per scenario, {crs.name} (EPSG:{epsg}), units "
        f"{crs.axis_info[0].unit_name}. " + (rule.gis.get("note", "") or "") + "\n", encoding="utf-8")
    return out


@awake()
def build_maps(run, imagery_getter=None) -> dict[str, Any]:
    """Everything under out/maps. One sheet set carries every limit the regulator requires (inundation_maps.pdf),
    or the screening corridor before there are HEC-RAS results (inundation_screening.pdf). Returns {"set": {"pdf",
    "images"}, "limits", "printed", "sheets", "layers", "gis", "web", "qgis", "notes", "problems", "credits",
    "is_screening"}."""
    p, d = run.project, run.project.dam
    mdir = run.outdir / "maps"
    mdir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    tell = progress.of(run.say)
    tell.start("map_layers")
    retry_parcels(run)
    base = collect_layers(run)
    if fetch_buildings_again(run, base):
        base = collect_layers(run)
    if not base.floods:
        return {"problems": ["There is no flood to draw: HEC-RAS has not run, and the look-up of the official sources has not found the valley below the dam."], "sheets": [],
                "is_screening": True}
    shown = list(base.floods) if base.screening else (base.printed or list(base.floods))
    all_floods = [g for sid in shown for g in SH._geoms(base.floods[sid])]
    labels = [(x["longitude"], x["latitude"]) for x in base.locations]
    homes = [(r["longitude"], r["latitude"]) for r in base.impacts.properties] if base.impacts is not None else []
    plan = SH.plan(base.line, all_floods, labels, (d.longitude, d.latitude), SH.Settings.from_project(p), homes)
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

    csv_path = mdir / "impacted_properties.csv"
    take_away(csv_path)
    if base.impacts is not None:
        _sheets_showing(plan, base.impacts)
        write_property_table(csv_path, base.impacts)
    _, parcel_credit, pprob = parcels_for(run)
    problems += pprob
    meta = {"dam": d.name, "nid": d.nid_id, "dam_lonlat": (d.longitude, d.latitude), "parcel_credit": parcel_credit}
    out: dict[str, Any] = {"sheets": plan, "is_screening": base.screening, "limits": sorted(base.floods),
                           "printed": list(base.printed), "notes": list(base.notes), "impacts": base.impacts,
                           "sections": base.sections, "section_names": base.section_names}
    name = "screening" if base.screening else "maps"
    pdf, pictures = mdir / f"inundation_{name}.pdf", not (p.mapping.imagery == "none" or (run.offline and imagery_getter is None))
    store, mark = mdir / "sheets_drawn.json", KS.mark(plan, base, meta, name, pictures and [p.mapping.imagery, d.state])
    if old := KS.look(store, mark):  # nothing that they show has changed
        tell.start("map_sheets")
        tell.there()
        imgs = [run.outdir / "figures" / "sheets" / Path(f).name for f, *_ in old["files"][1:]]
        credits.update({c: c for c in old["credits"]})
    else:
        if pictures:  # every sheet's imagery at once, a few at a time: the services take 10 to 60 s per sheet
            from concurrent.futures import ThreadPoolExecutor

            reqs = list({(tuple(b), w, h) for b, w, h in (s.imagery_request() for s in plan)})
            tell.size("map_sheets", 5.0 * len(plan))
            tell.start("map_imagery", 4.0 * len(reqs))
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i, (key, res) in enumerate(zip(reqs, pool.map(fetch, reqs)), 1):
                    fetched[key] = res
                    tell.at(i / len(reqs))
        for old in [store, *mdir.glob("inundation_*.pdf"), *(run.outdir / "figures" / "sheets").glob("*.jpg")]:
            take_away(old)  # sets from earlier runs (scenario names change with the rule)
        tell.start("map_sheets", 5.0 * len(plan))
        imgs = SH.write_pdf(pdf, plan, base, "screening" if base.screening else "", meta,
                            imagery, run.outdir / "figures" / "sheets", stem=name, drawn=lambda i: tell.at(0.9 * i / len(plan)))
        if mark and all(img is not None for img, _ in fetched.values()):  # a picture that did not come is asked for again the next time
            KS.keep(store, mark, [pdf, *imgs], credits=sorted(credits))
    out["set"] = {"pdf": pdf, "images": imgs}
    out["layers"] = write_layers(mdir, base, plan, d)
    if not base.screening:
        out["gis"] = write_gis(mdir / "gis", base, run.project)
    from . import qgis, webmap

    out["web"] = webmap.write(mdir / "interactive_map.html", out["layers"], d, base.screening)
    out["qgis"] = qgis.write(mdir / "openeap_maps.qgs", out["layers"], d)
    out["problems"] = sorted(set(problems))
    out["credits"] = sorted(credits)
    return out
