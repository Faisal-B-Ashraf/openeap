"""Side streams that join the reach below the dam, from the NHDPlus network.

NHDPlus V2 flowlines carry their network attributes (value-added attributes): every flowline has a
hydrologic sequence number (hydroseq) and the number of the flowline it drains into (dnhydroseq), plus
its total upstream drainage area (totdasqkm), GNIS name and EROM mean annual flow (qe_ma, gage-adjusted).
A side stream's last flowline drains into a flowline of the downstream mainstem, so the side streams of
the reach are the flowlines whose dnhydroseq is a mainstem hydroseq and that are not themselves on the
mainstem. One filtered query on the USGS National Hydrologic Geospatial Fabric feature service (OGC API
Features; it replaced the WaterData GeoServer, retired with HTTP 410 in 2026) finds them all.

For each side stream large enough to matter, OpenEAP also measures what the SCS lag and curve number need
(the same methods as for the dam's own watershed): the NHDPlus basin, the flow length to the divide, the
3DEP land slope, and the NLCD / SSURGO curve number. The hydrology stage then runs the dam's design storm
over each one (coincident inflows) and writes HEC-RAS lateral inflow hydrographs.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from . import sources as S

FABRIC = "https://api.water.usgs.gov/fabric/pygeoapi"
COLLECTION = "nhdflowline_network"
ITEMS = f"{FABRIC}/collections/{COLLECTION}/items"
PAGE = 500
SQKM_TO_SQMI = 0.386102
KM_PER_MI = 1.609344
MIN_SQMI = 0.1  # smaller side streams are listed, not modeled
MAX_STORM_SQMI = 100.0  # larger ones get no storm: their flow is set by the engineer
MAX_MODELED = 12
COAST = "Coastline"  # the map draws the shores of the sea and of the Great Lakes as if they were rivers


def nhd_flowlines(http: S.Http, cql: str = "", geometry: bool = True, box: Optional[tuple[float, float, float, float]] = None) -> list[dict]:
    """NHDPlus V2 flowlines matching a CQL filter, or touching a box (west, south, east, north), every page. A misspelt field matches nothing (no error),
    so callers check that what must exist came back."""
    out, offset = [], 0
    while True:
        params = {"f": "json", **({"filter": cql, "filter-lang": "cql-text"} if cql else {}), **({"bbox": ",".join(f"{v:.5f}" for v in box)} if box else {}), "limit": PAGE, "offset": offset}
        if not geometry:
            params["skipGeometry"] = "true"
        feats = http.get_json(ITEMS, params).get("features", [])
        out += feats
        if len(feats) < PAGE:
            return out
        offset += PAGE


def _props(f: dict) -> dict:
    return {k.lower(): v for k, v in (f.get("properties") or {}).items()}


def _lonlat(p) -> tuple[float, float]:
    """Guard against lat/lon order (some services swap it for EPSG:4326/4269); CONUS longitudes are negative."""
    a, b = float(p[0]), float(p[1])
    return (b, a) if a > 0 and b < 0 else (a, b)


def name_of(p: dict[str, Any]) -> str:
    """The stream's name on the map, or "". A name has a number in the national list of names. What has none is a remark somebody left there ("Area has been channelized")."""
    return str(p.get("gnis_name") or "").strip() if "gnis_id" not in p or str(p["gnis_id"] or "").strip() else ""


def _lines(f: dict) -> list[list[tuple[float, float]]]:
    g = f.get("geometry") or {}
    parts = [g.get("coordinates") or []] if g.get("type") == "LineString" else (g.get("coordinates") or [])
    return [[_lonlat(p) for p in ln] for ln in parts if ln]


def _in_list(ids) -> str:
    return ",".join(str(int(i)) for i in ids)


def shore(http: S.Http, field: str, numbers: Sequence[int]) -> set[int]:
    """Those of these pieces of the map that are a shore, by their comid. field: what the numbers are, comid or hydroseq."""
    return {int(p["comid"]) for p in map(_props, nhd_flowlines(http, f"{field} IN ({_in_list(numbers)})", geometry=False)) if p.get("ftype") == COAST} if numbers else set()


def at_the_shore(http: S.Http, river: list[dict]) -> bool:
    """Does the map go on along a shore from the end of this river? Then it runs into the sea, or into one of the Great Lakes. river: the attributes of its pieces."""
    return bool(shore(http, "hydroseq", [p["dnhydroseq"] for p in river if int(p.get("terminalfl") or 0) == 1 and int(p.get("dnhydroseq") or 0)]))


def downstream(http: S.Http, comid: int, km: float) -> tuple[list[dict], list[dict]]:
    """The pieces of the downstream mainstem from this one on, the way USGS NLDI gives them, and apart from them those of the shore. From a river's mouth the map goes on along the shore, as if that were the river."""
    number = lambda f: int(f["properties"].get("nhdplus_comid") or 0)  # noqa: E731
    every = sorted(S.nldi_navigate(http, comid, "DM", "flowlines", km), key=lambda f: 0 if number(f) == int(comid) else 1)
    try:
        coast = shore(http, "comid", [number(f) for f in every if number(f)])
    except Exception:  # noqa: BLE001 - the side streams ask the same service later, and say so when it fails
        coast = set()
    return [f for f in every if number(f) not in coast], [f for f in every if number(f) in coast]


def _own_areas(joining: list[dict], by_hs: dict[int, dict], above: dict[int, dict]) -> dict[int, float]:
    """By comid, the square miles that each joining stream adds to the mainstem. The drainage area of a side channel holds the whole river's, so where the
    areas above a confluence add up to more than the area below it, the largest stream that joins there brings some of the river's own water back."""
    out = {}
    for dn in {int(p["dnhydroseq"]) for p in joining}:
        below, main = by_hs.get(dn, {}).get("totdasqkm"), above.get(dn, {}).get("totdasqkm")
        here = sorted((p for p in joining if int(p["dnhydroseq"]) == dn and p.get("totdasqkm") is not None), key=lambda p: -float(p["totdasqkm"]))
        if below is None or main is None:
            continue
        twice = max(float(main) + sum(float(p["totdasqkm"]) for p in here) - float(below), 0.0)
        for p in here:
            shared = min(twice, float(p["totdasqkm"]))
            out[int(p["comid"])] = (float(p["totdasqkm"]) - shared) * SQKM_TO_SQMI
            twice -= shared
    return out


def river_end(main: list[dict], line: list[tuple[float, float]], dam_lon: float, dam_lat: float) -> Optional[dict[str, Any]]:
    """Where the mapped river ends and from where on the tide comes up it, in miles below the dam. None where it goes on beyond the reach and no tide comes in. main: the attributes of the
    mainstem's flowlines. NHDPlus gives for each how far its lower end is from the end of the river (pathlength, km), whether it is the last one (terminalfl) and whether the tide reaches it (tidal)."""
    rows = [p for p in main if p.get("pathlength") is not None and p.get("lengthkm") is not None and float(p["pathlength"]) >= 0]  # -9999: a piece of the coast
    ends, tidal = (any(int(p.get(k) or 0) == 1 for p in rows) for k in ("terminalfl", "tidal"))
    if not line or not (ends or tidal):
        return None
    left = min(float(p["pathlength"]) for p in rows)  # from the end of the line to the end of the river
    mapped = S.length_below(line, dam_lon, dam_lat)
    up = max((float(p["pathlength"]) + float(p["lengthkm"]) - left for p in rows if int(p.get("tidal") or 0) == 1), default=0.0)
    return {"river_mile": round(mapped + left / KM_PER_MI, 2), "in_reach": ends, "tidal_from_mile": round(max(mapped - up / KM_PER_MI, 0.0), 2) if tidal else None}


def find_side_streams(http: S.Http, mainstem_comids: list[int], line: list[tuple[float, float]],
                      dam_lon: float, dam_lat: float, last: Optional[list[int]] = None, met: Sequence[dict] = ()) -> dict[str, Any]:
    """Side streams joining the downstream mainstem below the dam, with confluence river miles, and where the river ends (shore: whether in the sea or in one of the Great Lakes). Where the flood goes over land from one mapped stream to the next (overland.py), last has the pieces of the
    last one, the only one that tells where the way ends, and met its stretches over land, or along the dam's own stream (own_stream.py; sqmi: what drains to that). The map cuts a stream only at its confluences, so the
    flood comes to the next one somewhere in the middle of a piece: all that joins at the upper end of that piece comes down it to this place."""
    if not mainstem_comids and (own := next((x for x in met if x.get("into") == "shore"), None)):  # nothing of the map below the dam
        end = {"river_mile": round(S.length_below(line, dam_lon, dam_lat), 2), "in_reach": True, "tidal_from_mile": None}
        return {"side_streams": [], "reach_end_area_sqmi": own["sqmi"], "mainstem_names": [], "river_end": end, "shore": True}
    if not mainstem_comids:
        raise ValueError("needs the NHDPlus downstream mainstem")
    main = [_props(f) for f in nhd_flowlines(http, f"comid IN ({_in_list(mainstem_comids)})", geometry=False)]
    if not main:
        raise ValueError("the NHDPlus feature service returned none of the mainstem flowlines (service or field names "
                         "changed?), so side streams cannot be listed")
    by_hs = {int(p["hydroseq"]): p for p in main if p.get("hydroseq") is not None}
    above = {int(p["dnhydroseq"]): p for p in main if p.get("dnhydroseq") is not None}  # mainstem segment just upstream
    main_ids = {int(p["comid"]) for p in main}
    for x in met:
        q = next((p for p in main if x.get("sqmi") and int(p["comid"]) == int(x["comid"])), None)
        if q is not None and q.get("hydroseq") is not None:
            above[int(q["hydroseq"])] = {"totdasqkm": x["sqmi"] / SQKM_TO_SQMI}
    cand = nhd_flowlines(http, f"dnhydroseq IN ({_in_list(by_hs)})")
    own = _own_areas([p for p in map(_props, cand) if int(p["comid"]) not in main_ids and int(p.get("divergence") or 0) != 2], by_hs, above)
    by_id, comes_down = {int(p["comid"]): p for p in main}, {int(x["comid"]): x for x in met if x.get("upper")}
    there = [by_id[int(c)] for c in mainstem_comids if int(c) in by_id]
    for p, q in zip(there, there[1:]):  # over land from the one stream to the next
        if q.get("hydroseq") is not None:
            above.setdefault(int(q["hydroseq"]), p)
    out = []
    for f in cand:
        p = _props(f)
        cid = int(p["comid"])
        if cid in main_ids or int(p.get("divergence") or 0) == 2:  # mainstem, or a minor distributary
            continue
        parts = _lines(f)
        if not parts:
            continue
        mouth = parts[-1][-1]  # NHD flowlines are digitized downstream: the last vertex is the mouth
        piece = comes_down.get(int((by_hs.get(int(p["dnhydroseq"])) or p)["comid"]))
        if piece:
            rm, mouth = piece["to_mile"], piece["upper"][-1]
        else:
            rm = S.miles_below(line, dam_lon, dam_lat, *mouth)[0] if line else 0.0
        if rm <= 0.02:  # joins at or above the dam (reservoir inflow)
            continue
        da = float(p.get("totdasqkm") or 0.0) * SQKM_TO_SQMI
        recv = above.get(int(p["dnhydroseq"]))
        main_da = float(recv["totdasqkm"]) * SQKM_TO_SQMI if recv and recv.get("totdasqkm") is not None else None
        qma = next((p[k] for k in ("qe_ma", "qa_ma") if p.get(k) not in (None, "", -9998)), None)
        mine = own.get(cid, da)
        again = da > 1.5 * mine + 0.5  # a channel round an island, which brings the river's own water back
        if again:
            if mine < MIN_SQMI:
                continue
            qma, da = float(qma) * mine / da if qma is not None else None, mine
        out.append({
            "name": name_of(p) or "Unnamed tributary",
            "comid": cid,
            "river_mile": round(rm, 2),
            "mouth": [round(mouth[0], 6), round(mouth[1], 6)],
            "drainage_area_sqmi": round(da, 2),
            "mainstem_area_above_sqmi": round(main_da, 2) if main_da is not None else None,
            "receiving_river": bool(main_da is not None and da > main_da),
            "mean_flow_cfs": round(float(qma), 1) if qma is not None else None,
            **({"side_channel": True} if again else {}),
            **({"then": piece["upper"]} if piece else {}),  # its water's way on from the end of its own line
        })
    out.sort(key=lambda t: t["river_mile"])
    end_da = max(float(p.get("totdasqkm") or 0.0) for p in main) * SQKM_TO_SQMI
    names = sorted({name_of(p) for p in main} - {""})
    lowest = main if last is None else [p for p in main if int(p["comid"]) in last]
    return {"side_streams": out, "reach_end_area_sqmi": round(end_da, 2), "mainstem_names": names, "river_end": river_end(lowest, line, dam_lon, dam_lat), "shore": at_the_shore(http, lowest)}


def path_to_mouth(http: S.Http, comid: int, km: float = 8.0) -> list[tuple[float, float]]:
    """The mapped line of a side stream from up to `km` above its mouth down to it, along its main stem. comid: its last flowline."""
    feats = S.nldi_navigate(http, comid, "UM", "flowlines", km)
    own = [f for f in feats if str((f.get("properties") or {}).get("nhdplus_comid")) == str(comid)]
    if not own:
        return []
    segs = [ln for f in feats if f is not own[0] for ln in _lines(f)]
    out = [q for ln in _lines(own[0]) for q in ln]
    while segs:  # flowlines run downstream: the next one up ends where this one starts
        j = min(range(len(segs)), key=lambda k: math.dist(segs[k][-1], out[0]))
        if math.dist(segs[j][-1], out[0]) > 0.0005:
            break
        out = segs.pop(j)[:-1] + out
    return out


def basin_inputs(http: S.Http, comid: int, n_points: int = 120) -> dict[str, Any]:
    """Drainage area, hydraulic length, land slope and curve number for one side stream (same methods as the dam's)."""
    from . import flow_length as FL

    geom = S.nldi_basin(http, comid)["features"][0]["geometry"]
    fx = FL.of(http, comid, geom)
    return {"basin_area_sqmi": round(S.geodesic_area_sqmi(geom), 2), "hydraulic_length_ft": fx["total_ft"] or None, "length_by": fx["by"], "channel_length_ft": fx["channel_ft"], "divide_extension_ft": fx["extension_ft"],
            **land_inputs(http, geom, n_points)}


def land_inputs(http: S.Http, geom: dict, n_points: int = 120) -> dict[str, Any]:
    """Land slope and curve number of a watershed."""
    from . import landcover as LC

    out: dict[str, Any] = {}
    pts = S.grid_in_polygon(geom, n_points)
    z = S.dep_sampler(http)
    dd = 30.0
    lat0 = pts[0][1] if pts else 40.0
    dlon, dlat = dd / (111_320.0 * math.cos(math.radians(lat0))), dd / 111_320.0
    zs = z([q for (x, y) in pts for q in ((x, y), (x + dlon, y), (x, y + dlat))])
    slopes = []
    for i in range(len(pts)):
        z0, ze, zn = zs[3 * i], zs[3 * i + 1], zs[3 * i + 2]
        if None not in (z0, ze, zn):
            slopes.append(100.0 * math.hypot(ze - z0, zn - z0) / (dd / 0.3048))
    out["watershed_slope_pct"] = round(sum(slopes) / len(slopes), 1) if len(slopes) >= 10 else None
    c = LC.composite_cn(LC.nlcd_at(http, pts), LC.soil_groups_at(http, pts))
    out["curve_number"] = c.cn
    out["cn_note"] = c.summary()
    return out


def modeled(streams: list[dict]) -> list[dict]:
    """The side streams that get a storm: at least MIN_SQMI, at most MAX_STORM_SQMI, largest first, capped."""
    ok = [t for t in streams if MIN_SQMI <= t["drainage_area_sqmi"] <= MAX_STORM_SQMI and not t.get("side_channel")]
    return sorted(ok, key=lambda t: -t["drainage_area_sqmi"])[:MAX_MODELED]


def mean_flow_from_gage(da_sqmi: float, gage_mean_cfs: Optional[float], gage_da_sqmi: Optional[float]) -> Optional[float]:
    if not gage_mean_cfs or not gage_da_sqmi:
        return None
    return round(gage_mean_cfs * da_sqmi / gage_da_sqmi, 1)
