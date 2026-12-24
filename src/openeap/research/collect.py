"""Collect facts about a dam from official services (no LLM).

Each step is independent: a failed service is logged and the rest still run, so a partial
research log is still useful. The Claude research agent builds on this log with what it
finds on the web (state records, inspection reports, surveys, PMP studies, FEMA models).
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlencode

from ..data import nid as nid_api
from ..plain import read_text
from . import landcover as LC
from . import place as PL
from . import sources as S
from . import tributaries as TR
from .evidence import EvidenceLog
from .terrain import analyze_crest, flow_direction

# bump when the collected facts change meaning or new steps are added; the guided setup refreshes older logs
COLLECTOR_VERSION = 10
SAMPLES_FILE = "lidar_samples.json"

# every fact the lidar step writes, including keys from earlier versions (removed on refresh)
LIDAR_KEYS = {"dam.lidar_crest_check", "dam.crest_elev_navd88_ft", "dam.toe_surface_navd88_ft", "dam.crest_above_toe_ft",
              "dam.crest_low_point_navd88_ft", "dam.crest_profile", "reservoir.water_surface_navd88_ft",
              "reservoir.water_surface_project_datum_ft", "project.datum_offset_ft",
              "dam.height_ft", "dam.streambed_navd88_ft", "reservoir.pool_above_streambed_ft"}


def _self_dam(f: dict, lon: float, lat: float, name: str) -> bool:
    g = f.get("geometry") or {}
    c = g.get("coordinates") if g.get("type") == "Point" else None
    if c:
        m_lon = 111_320 * math.cos(math.radians(lat))
        if math.hypot((c[0] - lon) * m_lon, (c[1] - lat) * 111_320) < 400:
            return True
    nm = (f["properties"].get("name") or "").lower()
    return bool(name) and name.lower().replace(" dam", "") in nm


def crest_candidates(flowline: list[tuple[float, float]], lon: float, lat: float, flow: tuple[float, float],
                     max_ft: float = 1500.0, limit: int = 20) -> list[tuple[float, float, float, str]]:
    """Other places to look for the dam crest when the NID point is not on it (NID coordinates are often
    on an abutment, at the outlet or at the owner's address). First along the dam axis from the NID point,
    then along the NHDPlus flow line (which runs through the dam), then beside the flow line along the
    axis (to reach a dry section next to an overflow spillway). Returns (lon, lat, ft from NID, where)."""
    from .terrain import _offset

    fx, fy = flow
    m_lon = 111_320.0 * math.cos(math.radians(lat))

    def dist(x, y):
        return math.hypot((x - lon) * m_lon, (y - lat) * 111_320.0) / 0.3048

    out: list[tuple[float, float, float, str]] = []
    for a in (100, -100, 200, -200, 300, -300):
        x, y = _offset(lon, lat, -fy * a, fx * a)
        out.append((x, y, abs(a), f"{abs(a)} ft along the dam axis from the NID point"))
    on_line: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in zip(flowline, flowline[1:]):
        seg = math.hypot((x1 - x0) * m_lon, (y1 - y0) * 111_320.0) / 0.3048
        n = max(1, int(seg // 100))
        for k in range(n):
            x, y = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
            if dist(x, y) <= max_ft:
                on_line.append((x, y))
    on_line.sort(key=lambda q: dist(*q))
    picked: list[tuple[float, float]] = []
    for q in on_line:
        if all(math.hypot((q[0] - r[0]) * m_lon, (q[1] - r[1]) * 111_320.0) / 0.3048 >= 90 for r in picked):
            picked.append(q)
        if len(picked) >= 6:
            break
    for x, y in picked:
        out.append((x, y, dist(x, y), f"on the NHDPlus flow line {dist(x, y):.0f} ft from the NID point"))
    for x, y in picked[:3]:
        for a in (150, -150):
            xx, yy = _offset(x, y, -fy * a, fx * a)
            out.append((xx, yy, dist(xx, yy), f"{abs(a)} ft along the dam axis from the flow line, "
                                               f"{dist(xx, yy):.0f} ft from the NID point"))
    return out[:limit]


PLACE_STEP = "The dam's place (USGS 3DEP lidar)"

def _on_the_line(z, seen: dict, length_ft: float):
    """The crest where the lidar search found it: five profiles square to it along its inner half, and of those that show a crest the one with the middle elevation."""
    from .terrain import _offset

    flow = PL.down(seen)
    spots = [_offset(*seen["middle"], -flow[1] * a * length_ft, flow[0] * a * length_ft) for a in (0.0, -0.125, 0.125, -0.25, 0.25)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        got = list(pool.map(lambda q: analyze_crest(z, *q, flow, length_ft, step_ft=12.5, near_ft=75.0), spots))
    good = sorted((c for c in got if c.resolved), key=lambda c: c.crest_elev_ft)
    return good[(len(good) - 1) // 2] if good else got[0]


# the steps that a cascade decision changes: the flow path (needed by the rest), then the flood corridor and what is in
# it. The side streams stay as they are.
FLOOD_STEPS = ("USGS NLDI flow path", "Sizeable dams up- and downstream (NID)",
               "Downstream locations (roads, buildings, facilities)", "Homes and road access around the flood")


def collect(project, ev: EvidenceLog, http: Optional[S.Http] = None, reach_mi: Optional[float] = None,
            printer: Callable[[str], None] = print, only: Optional[tuple[str, ...]] = None, move: bool = False) -> EvidenceLog:
    """Run every step, or the named ones (the other facts in the log stay as they are).
    move: where the lidar clearly shows the dam away from the project's point, look everything up at the lidar's place.
    Without it that place is only kept as a fact."""
    http = http or S.Http()
    reach_mi = reach_mi or project.reach_mi
    d = project.dam
    lon, lat = d.longitude, d.latitude
    # lidar samples below the dam, kept beside the facts: a cascade decision redraws the flood over the same ground
    kept = Path(ev.path).parent / SAMPLES_FILE if ev.path else None
    samples: dict[str, float] = {}
    if only is not None and kept is not None and kept.exists():
        try:
            samples = json.loads(kept.read_text(encoding="utf-8"))
        except ValueError:
            pass
    if only == FLOOD_STEPS and ev.first("downstream.mainstem_names") is None:  # a log from before that fact was kept
        only = (*only, "Side streams below the dam (NHDPlus)")
    before = list(ev.facts)  # held so that their ids are not reused by new facts
    earlier = {id(f) for f in before}

    def step(name, fn):
        if only is not None and name not in only:
            return
        try:
            fn()
            ev.note(f"{name} ok")
            printer(f"  ✓ {name}")
        except Exception as e:  # keep going; record the gap
            ev.note(f"{name} failed: {type(e).__name__}: {e}")
            printer(f"  ✗ {name}: {type(e).__name__}: {e}")

    # ---- NID ---------------------------------------------------------------
    def nid():
        if not d.nid_id:
            raise ValueError("no NID id in project")
        inv = nid_api.fetch_inventory(d.nid_id)
        url = f"{nid_api.BASE}/dams/{d.nid_id}/inventory"
        src = "USACE National Inventory of Dams"
        f = nid_api.to_dam_fields(inv)
        for k, u in (("height_ft", "ft"), ("crest_length_ft", "ft"), ("max_storage_acft", "ac-ft"),
                     ("normal_storage_acft", "ac-ft"), ("surface_area_acres", "acres"), ("drainage_area_sqmi", "sq mi"),
                     ("nid_max_discharge_cfs", "cfs"), ("year_completed", ""), ("hazard_class", ""), ("dam_type", "")):
            if k in f:
                ev.add(key=f"dam.{k}", value=f[k], units=u, source=src, url=url, method="NID inventory field")
        for k, v in nid_api.describe(inv).items():
            ev.add(key=f"nid.{k.replace(' ', '_')}", value=v, source=src, url=url,
                   method="NID coded field decoded with the NID code tables (api/domains)")
        for k in ("designerNames", "eapLastRevDate", "inspectionDate", "conditionAssessDetail", "stateRegulatoryAgency",
                  "spillwayWidth", "dataUpdated"):
            if inv.get(k) not in (None, ""):
                ev.add(key=f"nid.{k}", value=inv[k], source=src, url=url, method="NID inventory field")

    step("NID inventory", nid)

    # ---- the dam itself in the lidar: the inventory's point can lie on the hillside beside it, or further off -------
    state: dict = {}

    def place():
        nonlocal lon, lat
        if not (getattr(d, "height_ft", None) and getattr(d, "crest_length_ft", None)):
            raise ValueError("needs the dam's height and crest length")
        got = PL.look(http, lon, lat, float(d.crest_length_ft), float(d.height_ft), getattr(d, "state", None))
        if got is None:
            raise ValueError("the lidar shows nothing like a dam of this size on the stream near this point")
        was = PL.known(ev)
        if was and was.get("used") == "lidar" and PL.far_ft(was["middle"], (lon, lat)) <= PL.SAME_FT:
            got.update(point=was["point"], off_ft=was["off_ft"], used="lidar")  # moved there earlier: keep where it came from
        else:
            far = got["sure"] and got["off_ft"] > PL.OFF_FT
            got["used"] = "lidar" if move and far and getattr(d, "place", None) != "given" else "given"
        if got["used"] == "lidar":
            lon, lat = got["middle"]
        ev.add(key=PL.FACT, value=got, units="lon, lat; ft NAVD88", source="USGS 3DEP lidar (bare earth)", url=PL.URL, origin="derived",
               method="the level line of the crest's length across the stream, within 3,000 ft along it, where the ground falls "
                      "away right below and water or lower ground lies above",
               note=f"{got['off_ft']:,} ft from the point given for the dam"
                    + ("" if got["sure"] else "; a bank of the dam's length, but no lake above it" if got["clear"] else "; not clear enough to go by"))

    step(PLACE_STEP, place)

    # ---- NLDI: reach, flow path, dams, gages, basin -------------------------
    def reach():
        c = S.nldi_comid(http, lon, lat)
        state["comid"] = c["comid"]
        url = f"{S.NLDI}/comid/position?" + urlencode({"f": "json", "coords": f"POINT({lon} {lat})"})
        ev.add(key="watershed.nhdplus_comid", value=c["comid"], source="USGS NLDI", url=url, method="NHDPlus reach at dam point")
        km = reach_mi * 1.609344
        fl = S.nldi_navigate(http, c["comid"], "DM", "flowlines", km)
        fl.sort(key=lambda f: 0 if f["properties"].get("nhdplus_comid") == c["comid"] else 1)
        line = S.flowline_coords(fl)
        state["flowline"] = line
        state["dm_comids"] = [int(f["properties"]["nhdplus_comid"]) for f in fl if f["properties"].get("nhdplus_comid")]
        ev.add(key="watershed.downstream_flowline", value=[[round(x, 6), round(y, 6)] for x, y in line],
               source="USGS NLDI", url=f"{S.NLDI}/comid/{c['comid']}/navigation/DM/flowlines?distance={km:.0f}",
               method=f"NHDPlus downstream mainstem, {reach_mi:g} mi")

    step("USGS NLDI flow path", reach)

    def dams():
        comid = state["comid"]
        km = reach_mi * 1.609344
        line = state.get("flowline") or []
        for mode, key, dist in (("DM", "watershed.downstream_dams", km), ("UM", "watershed.upstream_dams", 80.0)):
            fs = [f for f in S.nldi_navigate(http, comid, mode, "ref_dams", dist) if not _self_dam(f, lon, lat, d.name)]
            items = []
            for f in fs:
                p = f["properties"]
                it = {"name": p.get("name"), "id": p.get("identifier"), "uri": p.get("uri")}
                g = f.get("geometry") or {}
                if g.get("type") == "Point":
                    it["longitude"], it["latitude"] = (round(float(v), 6) for v in g["coordinates"][:2])
                    if mode == "DM" and line:
                        it["river_mile"] = round(S.miles_along(line, *g["coordinates"][:2])[0], 2)
                items.append(it)
            ev.add(key=key, value=items, source="USGS NLDI / geoconnex reference dams",
                   url=f"{S.NLDI}/comid/{comid}/navigation/{mode}/ref_dams?distance={dist:.0f}",
                   method=f"dams on the {'downstream' if mode == 'DM' else 'upstream'} mainstem within {dist:.0f} km")

    step("Dams on the mainstem (up/downstream)", dams)

    def gages():
        comid = state["comid"]
        fs = S.nldi_navigate(http, comid, "DM", "nwissite", reach_mi * 1.609344)
        ev.add(key="watershed.downstream_gages",
               value=[{"id": f["properties"].get("identifier"), "name": f["properties"].get("name"), "uri": f["properties"].get("uri")} for f in fs],
               source="USGS NLDI / NWIS", url=f"{S.NLDI}/comid/{comid}/navigation/DM/nwissite?distance={reach_mi * 1.609344:.0f}",
               method="USGS streamgages downstream (calibration / validation)")

    step("USGS gages downstream", gages)

    def basin():
        comid = state["comid"]
        b = S.nldi_basin(http, comid)
        state["basin"] = b["features"][0]["geometry"]
        a = S.geodesic_area_sqmi(state["basin"])
        ev.add(key="dam.drainage_area_sqmi", value=round(a, 2), units="sq mi", source="USGS NLDI basin",
               url=f"{S.NLDI}/comid/{comid}/basin?f=json", origin="derived",
               method="geodesic area of the NHDPlus upstream basin at the dam reach (reach outlet, may slightly exceed the dam)")

    step("Drainage area from NHDPlus basin", basin)

    # ---- watershed length and land slope, for the SCS lag time ---------------
    def length_slope():
        comid = state["comid"]
        fl = S.nldi_navigate(http, comid, "UM", "flowlines", 1000.0)
        fx = S.flow_length_ft(fl, state.get("basin"))
        L = fx["total_ft"]
        if L:
            ext = (f" plus {fx['extension_ft']:,.0f} ft from the channel head on to the basin divide (the lag equation's "
                   "flow length runs from the divide; NEH 630 Ch. 15)") if fx["extension_ft"] else (
                   "; the SCS hydraulic length runs on to the divide, so this is short (shorter lag, higher peak)")
            ev.add(key="hydrology.hydraulic_length_ft", value=L, units="ft",
                   source="USGS NLDI upstream mainstem" + (" and basin (extension to the divide)" if fx["extension_ft"] else ""),
                   url=f"{S.NLDI}/comid/{comid}/navigation/UM/flowlines?distance=1000", origin="derived",
                   method=f"NHDPlus upstream mainstem from the dam reach to its channel head ({fx['channel_ft']:,.0f} ft){ext}")
        geom = state.get("basin")
        if not geom:
            raise ValueError("needs the NHDPlus basin")
        pts = S.grid_in_polygon(geom, 150)
        z = S.dep_sampler(http)
        dd = 30.0  # m
        lat0 = pts[0][1] if pts else lat
        dlon, dlat = dd / (111_320.0 * math.cos(math.radians(lat0))), dd / 111_320.0
        trip = [q for (x, y) in pts for q in ((x, y), (x + dlon, y), (x, y + dlat))]
        zs = z(trip)
        slopes = []
        for i in range(len(pts)):
            z0, ze, zn = zs[3 * i], zs[3 * i + 1], zs[3 * i + 2]
            if None not in (z0, ze, zn):
                slopes.append(100.0 * math.hypot(ze - z0, zn - z0) / (dd / 0.3048))
        if len(slopes) < 10:
            raise ValueError(f"only {len(slopes)} lidar points inside the basin")
        ev.add(key="hydrology.watershed_slope_pct", value=round(sum(slopes) / len(slopes), 1), units="%",
               source="USGS 3DEP lidar (bare earth)", url=f"{S.DEP}/getSamples", origin="derived",
               method=f"mean land slope at {len(slopes)} grid points in the NHDPlus basin (30 m differences)")

    step("Watershed length and land slope (for the lag time)", length_slope)

    # ---- curve number from land cover and soils --------------------------------
    def curve_number():
        geom = state.get("basin")
        if not geom:
            raise ValueError("needs the NHDPlus basin")
        pts = S.grid_in_polygon(geom, 150)
        used: dict[str, str] = {}
        classes = LC.nlcd_at(http, pts, used=used)
        cover, address = " and ".join(used), next(iter(used.values()), "")
        groups = LC.soil_groups_at(http, pts)
        c = LC.composite_cn(classes, groups)
        src = f"{cover} land cover + NRCS SSURGO soil groups, TR-55 Table 2-2"
        ev.add(key="hydrology.curve_number", value=c.cn, source=src, url=address,
               origin="derived",
               method=f"area-weighted SCS curve number (ARC II) at {c.points} grid points in the NHDPlus basin: the TR-55 "
                      "Table 2-2 value for the NLCD class and the SSURGO hydrologic soil group at each point (dominant "
                      "soil group of the map unit; dual groups use D, undrained). Table in config/curve_numbers.yaml",
               note=c.summary())
        ev.add(key="watershed.land_cover_pct", value={k: round(v, 1) for k, v in c.land_cover_pct.items()}, units="%",
               source=cover, url=address, origin="derived",
               method=f"share of {c.points} grid points in the NHDPlus basin")
        ev.add(key="watershed.soil_group_pct", value={k: round(v, 1) for k, v in c.soil_group_pct.items()}, units="%",
               source="NRCS SSURGO via Soil Data Access", url=LC.SDA, origin="derived",
               method="share of the land grid points by hydrologic soil group (dominant condition, dual groups as D)")

    step("Curve number from land cover and soils (MRLC NLCD, NRCS SSURGO)", curve_number)

    # ---- 3DEP crest / streambed / water surface ------------------------------
    def lidar():
        line = state.get("flowline")
        if not line:
            raise ValueError("needs the NLDI flow path for flow direction")
        z = S.dep_sampler(http)
        seen = PL.line_at(ev, lon, lat)
        if seen:
            ca, where = _on_the_line(z, seen, float(d.crest_length_ft)), "on the crest that the lidar shows"
            flow = PL.down(seen)
        else:
            flow, where = flow_direction(line, lon, lat), "at the NID point"
            ca = analyze_crest(z, lon, lat, flow, d.crest_length_ft)
        first_problems = list(ca.problems)
        if not ca.resolved and not seen:
            places = crest_candidates(line, lon, lat, flow)
            with ThreadPoolExecutor(max_workers=5) as pool:  # five places at a time; the first that resolves is taken
                for k in range(0, len(places), 5):
                    some = places[k:k + 5]
                    hit = next(((c2, q[3]) for c2, q in zip(pool.map(
                        lambda q: analyze_crest(z, q[0], q[1], flow, d.crest_length_ft), some), some) if c2.resolved), None)
                    if hit:
                        ca, where = hit
                        break
        state["crest"] = ca
        url = f"{S.DEP}/getSamples"
        src = "USGS 3DEP lidar (bare earth)"
        ev.facts = [f for f in ev.facts if not (f.source == src and f.key in LIDAR_KEYS)]  # refresh, drop old keys
        ev.add(key="dam.lidar_crest_check", value=("resolved " + where) if ca.resolved else
               "not resolved: " + "; ".join(first_problems) + " (also searched along the dam axis and the flow line)",
               source=src, url=url, origin="derived",
               method="self-check of the valley profile (crest must be a high point above the toe, the reservoir and the "
                      "line across the valley); tried the NID point first, then nearby points along the dam axis and the "
                      "NHDPlus flow line")
        if ca.water_surface_ft is not None:
            ev.add(key="reservoir.water_surface_navd88_ft", value=round(ca.water_surface_ft, 1), units="ft NAVD88", source=src,
                   url=url, origin="derived", method="flat lidar return upstream of the dam (the pool on the lidar date)")
        if not ca.resolved:
            return
        meth = ("screening: highest point of a profile square to the crest, the middle one of five along it" if seen else
                "screening: highest point of the valley profile within 250 ft of the point where the dam was found")
        ev.add(key="dam.crest_elev_navd88_ft", value=round(ca.crest_elev_ft, 1), units="ft NAVD88", source=src, url=url,
               origin="derived", method=meth, note=f"at {ca.crest_lat:.5f}, {ca.crest_lon:.5f}, {where}")
        toe = "the tailwater WATER SURFACE (flat returns; the streambed is below it)" if ca.toe_is_water else \
              "ground or water at the toe (lidar does not see below water)"
        ev.add(key="dam.toe_surface_navd88_ft", value=round(ca.toe_elev_ft, 1), units="ft NAVD88", source=src, url=url,
               origin="derived", method="lowest lidar return 50 to 600 ft downstream of the crest", note=toe)
        ev.add(key="dam.crest_above_toe_ft", value=round(ca.crest_above_toe_ft, 1), units="ft", source=src, url=url,
               origin="derived", method="lidar crest minus the lowest lidar return downstream",
               note="a LOWER BOUND on the dam height: lidar cannot see the streambed under water or the foundation")
        ev.add(key="dam.crest_low_point_navd88_ft", value=round(ca.crest_low_ft, 1), units="ft NAVD88", source=src, url=url,
               origin="derived", method="lowest point across the valley within the middle 80% of the NID crest length",
               note=f"{ca.crest_low_offset_ft:+.0f} ft from the valley centerline (a spillway or a low spot)")
        ev.add(key="dam.crest_profile", value=[[round(a), round(b, 1)] for a, b in ca.crest_profile], units="ft, ft NAVD88",
               source=src, url=url, origin="derived", method="cross-valley profile through the crest")
        top = d.crest_elev_ft if getattr(d, "crest_elev_ft", None) is not None else (
            d.streambed_elev_ft + d.height_ft if getattr(d, "height_ft", None) else None)
        if top is not None:
            off = ca.crest_elev_ft - top
            ev.add(key="project.datum_offset_ft", value=round(off, 1), units="ft", source=src, url=url, origin="derived",
                   method=f"lidar crest ({ca.crest_elev_ft:.1f} ft NAVD88) minus the project top of dam ({top:g} ft); the crest "
                          "is dry and measurable, the streambed under water is not")
            if ca.water_surface_ft is not None:
                ev.add(key="reservoir.water_surface_project_datum_ft", value=round(ca.water_surface_ft - off, 1), units="ft",
                       source=src, url=url, origin="derived",
                       method="lidar pool (NAVD88) moved to the project datum with the crest-based offset")

    step("3DEP lidar crest, toe and pool", lidar)

    # ---- FEMA NFHL ------------------------------------------------------------
    def fema():
        av = S.nfhl_point(http, 0, lon, lat)
        pan = S.nfhl_point(http, 3, lon, lat)
        base = f"{S.NFHL}"
        if not av:
            ev.add(key="fema.effective_study", value=None, source="FEMA NFHL", url=f"{base}/0", method="no NFHL coverage at dam")
            return
        a = av[0]["attributes"]
        p = pan[0]["attributes"] if pan else {}
        ev.add(key="fema.effective_study", value={"study_id": a.get("STUDY_ID") or a.get("DFIRM_ID"), "firm_panel": p.get("FIRM_PAN"),
                                                   "panel_effective": S.epoch_ms_to_date(p.get("EFF_DATE"))},
               source="FEMA National Flood Hazard Layer", url=f"{base}/3/query?geometry={lon},{lat}", method="NFHL availability and FIRM panel at the dam")
        line = state.get("flowline") or []
        if not line:
            return
        xs_, ys_ = [x for x, _ in line], [y for _, y in line]
        bbox = (min(xs_) - 0.01, min(ys_) - 0.01, max(xs_) + 0.01, max(ys_) + 0.01)
        feats = S.nfhl_cross_sections(http, bbox, d.river)
        rows = []
        for f in feats:
            at = f["attributes"]
            paths = (f.get("geometry") or {}).get("paths") or []
            if not paths or at.get("WSEL_REG") in (None, -9999, -8888):
                continue
            pts = paths[0]
            mx, my = pts[len(pts) // 2][:2] if len(pts) > 2 else ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
            rm, off = S.miles_along(line, mx, my)
            if off > 2000:  # not on our flow path
                continue
            rows.append({"xs": at.get("XS_LTR"), "stream": at.get("WTR_NM"), "river_mile": round(rm, 3),
                         "wsel_1pct_ft": at.get("WSEL_REG"), "datum": at.get("V_DATUM"), "stream_stn": at.get("STREAM_STN"),
                         "source_cit": at.get("SOURCE_CIT")})
        rows.sort(key=lambda r: r["river_mile"])
        ev.add(key="fema.lettered_xs", value=rows, units="ft", source="FEMA National Flood Hazard Layer (S_XS)",
               url=f"{base}/14/query", method="regulatory 1%-annual-chance WSEL at lettered cross sections on the dam's flow path")

    step("FEMA effective study and 1% profile", fema)

    def zones():
        out = []
        for s in project.downstream:
            fz = S.nfhl_point(http, 28, s.longitude, s.latitude, outFields="FLD_ZONE,ZONE_SUBTY,SFHA_TF")
            z = fz[0]["attributes"] if fz else {}
            out.append({"location": s.name, "zone": z.get("FLD_ZONE"), "subtype": z.get("ZONE_SUBTY")})
        if out:
            ev.add(key="downstream.fema_zones", value=out, source="FEMA National Flood Hazard Layer (S_FLD_HAZ_AR)",
                   url=f"{S.NFHL}/28/query", method="effective flood zone at each listed downstream location")

    step("FEMA flood zone at downstream locations", zones)

    # ---- side streams below the dam ------------------------------------------------
    def side_streams():
        line = state.get("flowline") or []
        found = TR.find_side_streams(http, state.get("dm_comids") or [], line, lon, lat)
        streams = found["side_streams"]
        state["mainstem_names"] = found.get("mainstem_names") or []

        def inputs(t: dict) -> dict:
            try:
                return TR.basin_inputs(http, t["comid"])
            except Exception as e:  # keep the stream listed; the hydrology gate says it was not modeled
                return {"error": f"{type(e).__name__}: {e}"}

        with ThreadPoolExecutor(max_workers=4) as pool:  # the services take 10 to 25 s a stream
            big = TR.modeled(streams)
            for t, got in zip(big, pool.map(inputs, big)):
                t.update(got)
        total = sum(t["drainage_area_sqmi"] for t in streams)
        ev.add(key="downstream.side_streams", value=streams, units="sq mi, river miles below the dam",
               source="USGS NHDPlus V2 (Hydrologic Geospatial Fabric, NLDI), 3DEP lidar, MRLC NLCD, NRCS SSURGO",
               url=TR.ITEMS, origin="derived",
               method=(f"flowlines draining into the {reach_mi:g}-mi NHDPlus mainstem below the dam (dnhydroseq), with "
                       "total drainage area, GNIS name and EROM mean annual flow; for side streams of "
                       f"{TR.MIN_SQMI:g} to {TR.MAX_STORM_SQMI:g} sq mi (largest {TR.MAX_MODELED}) the NHDPlus basin, flow length "
                       "to the divide, 3DEP land slope and NLCD/SSURGO curve number, as for the dam's watershed"),
               note=(f"{len(streams)} side streams, {total:.1f} sq mi in all; the mainstem drains "
                     f"{found['reach_end_area_sqmi']:.1f} sq mi at the end of the reach"))
        ev.add(key="downstream.mainstem_names", value=state["mainstem_names"], source="USGS NHDPlus V2 (GNIS names)",
               url=TR.ITEMS, origin="derived", method="stream names of the mainstem flowlines below the dam")
        ev.add(key="downstream.reach_end_area_sqmi", value=found["reach_end_area_sqmi"], units="sq mi",
               source="USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=TR.ITEMS, origin="derived",
               method=f"total drainage area of the last mainstem flowline within {reach_mi:g} mi")

    step("Side streams below the dam (NHDPlus)", side_streams)
    if "mainstem_names" not in state:
        state["mainstem_names"] = ev.first("downstream.mainstem_names") or []

    # ---- other dams that could fail with this one (cascade.py): their NID records ----------
    def other_dams():
        from .. import cascade as C
        from . import dams as DM

        dn, up = ev.first("watershed.downstream_dams") or [], ev.first("watershed.upstream_dams") or []
        basin = state.get("basin")
        if basin is None and only is not None and state.get("comid"):
            basin = S.nldi_basin(http, state["comid"])["features"][0]["geometry"]
        on_path = lambda x, y: S.nldi_comid(http, x, y)["comid"] in (state.get("dm_comids") or [])  # noqa: E731
        below, above = DM.find(d, state.get("flowline") or [], dn, up, basin, reach_mi, state.get("mainstem_names") or [],
                               on_path)
        state["below"] = below
        said = getattr(project, "cascade_dams", None) or {}
        ev.add(key="watershed.cascade_upstream", value=[C.screen_upstream(C.overlay(r, said.get(r["key"])), d) for r in above], origin="derived",
               source="USACE National Inventory of Dams; USGS NLDI", url=f"{nid_api.BASE}/query",
               method=("dams on the upstream mainstem (NLDI) and NID dams inside the watershed, each with its NID record; "
                       "screened for a cascade failure (openeap/cascade.py): its reservoir released into this one, this "
                       "dam's breach peak from the regressions with that volume added"),
               note=f"{len(above)} dams, {sum(1 for r in above if C.sizeable(r))} sizeable")

    step("Sizeable dams up- and downstream (NID)", other_dams)

    # ---- downstream locations: crossings, buildings, critical facilities --------------------
    def locations():
        from .. import cascade as C
        from . import downstream as DS

        line = state.get("flowline")
        if not line:
            raise ValueError("needs the NHDPlus flow path below the dam")
        if not (d.height_ft and (d.max_storage_acft or d.normal_storage_acft)):
            raise ValueError("needs the dam height and storage (NID) for the screening breach peak")
        own_vol = float(d.max_storage_acft or d.normal_storage_acft)
        above = C.failing(project, ev, "upstream")  # the engineer said these fail into the reservoir
        vol = own_vol + sum(C.storage(r) for r in above)
        regs = DS.screening_peaks(float(d.height_ft), vol)
        q, ref = max(regs.values())
        base = float(d.nid_max_discharge_cfs or 0.0)
        side, side_basis = [], ""
        fs = ev.get("downstream.side_streams")
        streams = (fs[-1].value or []) if fs else []  # this run's, when it found them
        if streams:
            from ..data import atlas14

            def ddf():  # the hydrology stage's Atlas 14 table: the project's file, else NOAA PFDS
                path = project.path(project.hydrology.atlas14_csv)
                if path and path.exists():
                    return atlas14.parse_csv(read_text(path))
                return atlas14.parse_csv(http.get_text(atlas14.URL, {"lat": d.latitude, "lon": d.longitude, "data": "depth",
                                                                     "units": "english", "series": "pds"}))

            side, side_basis, _ = DS.flood_day_side_flows(project, streams, ddf_loader=ddf)
            side = [t for t in side if t["river_mile"] <= reach_mi]
        z = S.dep_sampler(http, saved=samples)

        def flood_with(domino: list[dict]) -> dict:
            return DS.screening_flood(z, line, lon, lat, {k: v[0] for k, v in regs.items()}, reach_mi,
                                      volume_acft=vol, base_cfs=base, side_flows=side, cascade=domino)

        flood = flood_with([])
        # the dams on the way, from the top down: each meets the flood of the failures above it
        said = getattr(project, "cascade_dams", None) or {}
        domino: list[dict] = []
        screened = []
        volume = vol
        for r in state.get("below") or []:
            r = C.overlay(r, said.get(r["key"]))
            r = C.screen_downstream(r, *DS.flood_at(flood, r["river_mile"]), volume, flood["sections"][-1]["river_mile"])
            screened.append(r)
            if r["include"] and C.usable(r):
                domino.append(_failing_dam(C, r))
                volume += C.storage(r)
                flood = flood_with(domino)
        if state.get("below") is not None:
            ev.add(key="watershed.cascade_downstream", value=screened, origin="derived",
                   source="USACE National Inventory of Dams; USGS NLDI", url=f"{nid_api.BASE}/query",
                   method=("dams on the flow path below (NLDI and NID), each with its NID record; screened for a cascade "
                           "failure (openeap/cascade.py): the routed breach flood and the storm flow arriving there against "
                           "the spillway capacity and the storage above normal pool"),
                   note=f"{len(screened)} dams, {sum(1 for r in screened if r['ask'])} likely overtopped by the breach flood")
        for r in C.failing(project, ev, "downstream"):  # entered by the engineer, not found above
            if r.get("by_hand") and r.get("river_mile") is not None:
                domino.append(_failing_dam(C, r))
                flood = flood_with(domino)
        flood["cascade"] = ([{"key": r["key"], "name": r.get("name") or r["key"], "position": "upstream",
                              "volume_acft": round(C.storage(r))} for r in above] + flood["cascade"])
        secs = flood["sections"]
        open_ = sum(1 for x in secs if not x["bounded"])
        ev.add(key="downstream.screening_flood", value=flood, units="ft NAVD88, cfs", origin="derived",
               source="USGS 3DEP lidar cross sections; breach peak-flow regression", url=f"{S.DEP}/getSamples",
               method=(f"{len(secs)} lidar sections across the NHDPlus flow path (from RM {DS.FIRST_RM:g}, every 0.25 mi to "
                       f"RM 3, then 0.5 mi, {2 * DS.HALF_WIDTH_FT:,.0f} ft wide). Breach peaks from "
                       + ", ".join(f"{r} ({v:,.0f} cfs)" for v, r in regs.values())
                       + f" with the pool at the top of dam, each a triangular hydrograph holding the {vol:,.0f} ac-ft "
                       "there, routed down the valley reach by reach (modified Puls, storage from the sections); the "
                       "largest routed peak governs at each section"
                       + (f", on top of the NID maximum discharge ({base:,.0f} cfs, the spillway's outflow with the "
                          "pool at the top of dam)" if base else "")
                       + (f", plus the inflow of {len(side)} side streams below their confluences "
                          f"({side_basis})" if side else (f" ({side_basis})" if side_basis else ""))
                       + ((". Cascade failures the engineer included: " + "; ".join(
                           (f"{c['name']} upstream, its {c['volume_acft']:,} ac-ft added to the volume" if c["position"] == "upstream"
                            else f"{c['name']} at RM {c['river_mile']:g}, its own {c['peak_cfs']:,} cfs breach peak routed and added "
                                 "from there down") for c in flood["cascade"])) if flood["cascade"] else "")
                       + ". This is the flood-day (pool at the top of dam) envelope, which covers the sunny-day "
                       "breach"
                       + f". Manning normal depth at each section, n = {DS.MANNING_N}, slope of the lidar low points "
                       "over 2 mi. Lidar sees "
                       "water surfaces, not the channel below them. A screening corridor for finding places, not an "
                       "inundation map; HEC-RAS decides which of them flood"),
               note=(f"peak {secs[0]['q_cfs']:,} cfs at RM {secs[0]['river_mile']:g}, {secs[-1]['q_cfs']:,} cfs at RM "
                     f"{secs[-1]['river_mile']:g}; water {min(x['depth_ft'] for x in secs):.0f} to "
                     f"{max(x['depth_ft'] for x in secs):.0f} ft deep"
                     + (f"; at RM {flood['hill']['river_mile']:g} the mapped stream runs into a hill, and the valley above it fills to {flood['hill']['lake_ft']:,.0f} ft" if flood.get("hill") else "")
                     + (f"; at {open_} sections the water reaches the end of the {2 * DS.HALF_WIDTH_FT:,.0f} ft section"
                        if open_ else "")))
        cor = DS.Corridor(flood, line, lon, lat)
        found: list[dict] = []
        errors = []
        try:
            xs = DS.crossings(http, line, lon, lat, min(reach_mi, flood["hill"]["river_mile"]) if flood.get("hill") else reach_mi)
            try:
                xs = sorted(xs + DS.bridges(http, cor, flood, xs, [d.river] + list(state.get("mainstem_names") or [])),
                            key=lambda c: c["river_mile"])
            except Exception as e:  # noqa: BLE001
                errors.append(f"bridges: {type(e).__name__}: {e}")
            ev.add(key="downstream.road_crossings", value=xs, origin="derived",
                   source="U.S. Census Bureau TIGER/Line roads and railroads (TIGERweb); FHWA National Bridge "
                          "Inventory (BTS NTAD)", url=f"{DS.TIGER}",
                   method="public roads and railroads that cross the NHDPlus flow path below the dam, with the NBI "
                          "bridge at each crossing",
                   note=f"{len(xs)} crossings")
            found += [{k: v for k, v in x.items() if k != "line"} for x in xs]
        except Exception as e:  # noqa: BLE001
            errors.append(f"road crossings: {type(e).__name__}: {e}")
        try:
            fac = DS.facilities(http, cor, flood, z)
            ev.add(key="downstream.critical_facilities", value=fac, origin="derived",
                   source="USGS National Structures Dataset (The National Map)", url=DS.NSD,
                   method="schools, hospitals, fire/EMS, police, prisons, post offices, town halls, courthouses, "
                          "campgrounds and railroad stations inside the screening corridor",
                   note=f"{len(fac)} facilities")
            found += fac
        except Exception as e:  # noqa: BLE001
            errors.append(f"critical facilities: {type(e).__name__}: {e}")
        try:
            bl = DS.buildings(http, cor, flood, z)
            groups = DS.group_buildings(bl)
            ev.add(key="downstream.buildings", value=groups, origin="derived",
                   source="FEMA USA Structures (ORNL / FEMA Geospatial Response Office)", url=DS.USA_STRUCTURES,
                   method=("buildings inside the screening corridor whose ground (3DEP bare earth at the building) is "
                           f"below its water surface, grouped by {DS.BIN_MI:g} mi and bank, with the population estimate"),
                   note=f"{len(bl)} buildings in {len(groups)} groups")
            ev.add(key="downstream.building_points", origin="derived",
                   value=[{"lon": round(b["lon"], 6), "lat": round(b["lat"], 6), "occ": b["occ"], "pop": b.get("pop"),
                           "addr": b.get("addr"), "river_mile": round(b["river_mile"], 2),
                           "depth_ft": None if b["depth_ft"] is None else round(b["depth_ft"], 1)} for b in bl],
                   source="FEMA USA Structures (ORNL / FEMA Geospatial Response Office)", url=DS.USA_STRUCTURES,
                   method="the buildings in the groups above, one point each, for the map sheets")
            found += groups
        except Exception as e:  # noqa: BLE001
            errors.append(f"buildings: {type(e).__name__}: {e}")
        try:
            pc = DS.parcels(http, cor, flood, d.state)
            record_parcels(ev, pc, d)
            if pc["source"] and pc["covered"] is None:
                ev.note(f"Tax parcels: {pc['source']}: {pc['note']}")
                printer(f"  ! Tax parcels: {pc['source']} did not answer; asked again when the maps are built")
        except Exception as e:  # noqa: BLE001
            errors.append(f"parcels: {type(e).__name__}: {e}")
        found = DS.unique_names(sorted(found, key=lambda x: x["river_mile"]))
        ev.add(key="downstream.locations", value=found, origin="derived",
               source="Census TIGER/Line, FEMA USA Structures, USGS National Structures Dataset, in a 3DEP screening "
                      "corridor", url=DS.USA_STRUCTURES,
               method="road and rail crossings, critical facilities and building groups below the dam, by river mile",
               note=f"{len(found)} locations" + (f"; not found: {'; '.join(errors)}" if errors else ""))
        if errors:
            raise RuntimeError("; ".join(errors))

    step("Downstream locations (roads, buildings, facilities)", locations)

    # ---- footprints and the road network around the flood: which homes it reaches and which it cuts off --------
    step("Homes and road access around the flood", lambda: homes_and_access(project, ev, http, state.get("flowline"), samples))
    # a fact this run wrote again replaces the earlier run's, even if its source or URL changed since; facts from
    # steps that failed this time, and the web agent's and the engineer's facts, stay
    fresh = {(f.key, f.origin) for f in ev.facts if id(f) not in earlier and f.origin in ("official_api", "derived")}
    ev.facts = [f for f in ev.facts if id(f) not in earlier or (f.key, f.origin) not in fresh]
    if samples and kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(samples))
    if only is None:
        ev.collector = COLLECTOR_VERSION
    ev.note("official-source collection finished")
    return ev


def record_parcels(ev: EvidenceLog, pc: dict, dam) -> None:
    """Keep what downstream.parcels returned: the parcels, and whether the state's service covers the corridor. The
    status replaces an earlier one."""
    if pc["covered"]:
        ev.add(key="downstream.parcels", value={"type": "FeatureCollection", "features": pc["features"]},
               origin="official_api", source=pc["source"], url=pc["page"],
               method="tax parcels touching the screening corridor, from the state's public parcel service "
                      "(config/parcels.yaml); parcel id and address kept, owner names left out",
               note=f"{len(pc['features'])} parcels")
    if pc["page"]:
        ev.facts = [f for f in ev.facts if f.key != "downstream.parcels_status"]
        ev.add(key="downstream.parcels_status", origin="derived", source=pc["source"], url=pc["page"],
               method="whether the state's public parcel service covers the corridor",
               value={"covered": pc["covered"], "state": dam.state, "county": dam.county, "page": pc["page"],
                      "service": pc["source"], "count": len(pc["features"]), "note": pc["note"]})


def _failing_dam(C, r: dict) -> dict:
    """A dam that fails too, as screening_flood takes it."""
    return {"key": r["key"], "name": r.get("name") or r["key"], "river_mile": float(r["river_mile"]),
            "peaks": C.breach_peaks(r), "volume_acft": C.storage(r)}


def derive_proposals(project, ev: EvidenceLog) -> None:
    """Turn strong official-source facts into proposed project updates (applied only after sign-off)."""
    d = project.dam
    off = ev.first("project.datum_offset_ft")
    if off is not None and project.datum_offset_ft is None:
        ev.propose("datum_offset_ft", off, "The lidar crest tied to the project top of dam gives the NAVD88 offset; "
                   "needed to compare with FEMA.",
                   ["project.datum_offset_ft"])
    pool = ev.first("reservoir.water_surface_project_datum_ft")
    if pool is not None and pool < d.streambed_elev_ft - 5.0:  # no water stands behind a dam below its foot
        pool = None
    normal = d.normal_pool_elev_ft
    how = "project normal pool"
    if normal is None and d.normal_storage_acft > 0:
        from ..hydrology import Reservoir

        r = Reservoir(d.model_copy(deep=True))
        normal = None if r.normal_pool_assumed else r.storage_elev(d.normal_storage_acft)
        how = "normal pool implied by the storage curve"
    if pool is not None and normal is None:
        ev.propose("dam.normal_pool_elev_ft", round(pool, 1), f"Nothing on the record tells where the normal pool stands; on the lidar date it stood at {pool:.1f} ft "
                   "(project datum, tied through the dam crest).", ["reservoir.water_surface_navd88_ft", "project.datum_offset_ft"])
    elif pool is not None and normal is not None and abs(pool - normal) > 3.0:
        ev.propose("dam.normal_pool_elev_ft", round(pool, 1),
                   f"Pool on the lidar date ({pool:.1f} ft on the project datum, tied through the dam crest) differs from "
                   f"the {how} ({normal:.1f} ft) by more than 3 ft; confirm the normal pool and the stage-storage curve "
                   "(record drawings or a bathymetric survey).",
                   ["reservoir.water_surface_navd88_ft", "project.datum_offset_ft"])
    dd = ev.first("watershed.downstream_dams")
    if dd is not None and sorted(x.get("name") or "" for x in dd) != sorted(project.downstream_dams_reviewed or []):
        ev.propose("downstream_dams_reviewed", [x.get("name") for x in dd],
                   "Dams found on the downstream mainstem by USGS NLDI.", ["watershed.downstream_dams"])


def homes_and_access(project, ev: EvidenceLog, http, line=None, samples: Optional[dict] = None) -> None:
    """The building footprints and the road network around the flood: which homes it reaches and which it cuts off."""
    from shapely.geometry import shape

    from . import access as AC
    from . import downstream as DS

    d = project.dam
    fl = ev.get("downstream.screening_flood")
    if not fl:
        raise ValueError("needs the screening corridor")
    if not ev.path:
        raise ValueError("needs a research folder to save the roads and footprints in")
    floods = [shape(DS.corridor_polygon(fl[-1].value))]
    ras = AC.ras_limits(project)
    line = line or ev.first("watershed.downstream_flowline")
    cor = DS.Corridor(fl[-1].value, line, d.longitude, d.latitude) if line else None
    got = AC.gather(http, floods + ras, (d.longitude, d.latitude), Path(ev.path).parent, cor, S.dep_sampler(http, saved=samples if samples is not None else {}))
    around = "the screening corridor" + (" and the imported HEC-RAS limits" if ras else "")
    ev.add(key="downstream.road_network", value=got["roads"], origin="derived",
           source="U.S. Census Bureau TIGER/Line roads (TIGERweb)", url=DS.TIGER,
           method=f"every drivable road within {AC.ROAD_MARGIN_FT / 5280:g} miles of {around}, for the cut-off "
                  "access check on the maps; the ground along those in the corridor from 3DEP lidar", note=f"{got['roads']['count']:,} roads")
    ev.add(key="downstream.footprints", value=got["footprints"], origin="derived",
           source="FEMA USA Structures footprints (ORNL / FEMA Geospatial Response Office)", url=DS.USA_STRUCTURES,
           method=f"building footprints within {AC.FLOOD_MARGIN_FT:g} ft of {around}, and along the roads it could "
                  "cut off", note=f"{got['footprints']['count']:,} buildings")
