"""Collect facts about a dam from official services (no LLM).

Each step is independent: a failed service is logged and the rest still run, so a partial
research log is still useful. The Claude research agent builds on this log with what it
finds on the web (state records, inspection reports, surveys, PMP studies, FEMA models).
"""

from __future__ import annotations

import copy
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlencode

from .. import net, progress
from ..computer import awake
from ..data import nid as nid_api
from ..plain import read_text, write_text
from ..project import DownstreamStructure
from . import flow_length as FL
from . import landcover as LC
from . import overland as OV
from . import own_stream as OS
from . import place as PL
from . import record_area as RA
from . import reservoir as RS
from . import same_reservoir as SR
from . import sources as S
from . import tides as TD
from . import tributaries as TR
from .evidence import EvidenceLog
from .terrain import analyze_crest, flow_direction, foot, like_the_dam

# bump when the collected facts change meaning or new steps are added; the guided setup refreshes older logs
COLLECTOR_VERSION = 12
ON_IT_FT = 1_000.0  # a dam or a gage so near to the flood's line stands on it
SAMPLES_FILE = "lidar_samples.json"

# every fact the lidar step writes, including keys from earlier versions (removed on refresh)
LIDAR_KEYS = {"dam.lidar_crest_check", "dam.crest_elev_navd88_ft", "dam.toe_surface_navd88_ft", "dam.crest_above_toe_ft", "dam.crest_above_foot_ft",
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


RECORD_STEP = "The drainage area on record against the streams near the dam (NHDPlus)"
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
OVERLAND_STEP = "Whether the mapped stream ends on dry land, and where a flood goes from there (NHDPlus, lidar)"
OWN_STEP = "The dam's own stream and watershed (USGS 3DEP lidar)"
FLOOD_STEPS = ("USGS NLDI flow path", OWN_STEP, OVERLAND_STEP, "Sizeable dams up- and downstream (NID)",
               "Downstream locations (roads, buildings, facilities)", "Homes and road access around the flood")


LOCATIONS_STEP = "Downstream locations (roads, buildings, facilities)"
# every step of a look-up in the order in which it runs, and the seconds that it takes on a usual computer and connection.
# The ones with 0 only run at a dam that needs them, near the sea for example
STEPS = {
    "NID inventory": 2.0, "Other dams and dikes at the same reservoir (NID)": 3.0, RECORD_STEP: 3.0, PLACE_STEP: 20.0, "USGS NLDI flow path": 3.0, OWN_STEP: 3.0, OVERLAND_STEP: 0.0,
    "Dams on the mainstem (up/downstream)": 2.0, "USGS gages downstream": 1.0, "Drainage area from NHDPlus basin": 1.0, "Watershed length and land slope (for the lag time)": 12.0,
    "Curve number from land cover and soils (MRLC NLCD, NRCS SSURGO)": 6.0, "3DEP lidar crest, toe and pool": 4.0, "Reservoir's volume by level (USGS 3DEP lidar)": 10.0,
    "FEMA effective study and 1% profile": 5.0, "FEMA flood zone at downstream locations": 3.0, "Side streams below the dam (NHDPlus)": 15.0,
    "Where the stream comes out into open tidal water (lidar, NOAA)": 0.0, "High tide where the river reaches the sea (NOAA)": 0.0,
    "Whether the river runs into one of the Great Lakes (lidar, Corps of Engineers)": 0.0, "Sizeable dams up- and downstream (NID)": 3.0, LOCATIONS_STEP: 15.0,
    "Homes and road access around the flood": 25.0,
}
NO_VOLUME = "needs the dam's height and the volume of the reservoir, which no record gives. Once they are entered in guided setup, OpenEAP looks again"


def ahead(only: Optional[tuple[str, ...]] = None) -> list[progress.Step]:
    """What a look-up goes through, or the named steps of it, for a progress bar."""
    return [progress.Step(name, name, seconds, "lookup") for name, seconds in STEPS.items() if only is None or name in only]


@awake()
def collect(project, ev: EvidenceLog, http: Optional[S.Http] = None, reach_mi: Optional[float] = None,
            printer: Callable[[str], None] = print, only: Optional[tuple[str, ...]] = None, move: bool = False) -> EvidenceLog:
    """Run every step, or the named ones (the other facts in the log stay as they are). printer: a progress.Progress of ahead() also hears which step begins.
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
    again = only is not None and PLACE_STEP not in only  # a part of the search, after a full one
    before = list(ev.facts)  # held so that their ids are not reused by new facts
    earlier = {id(f) for f in before}

    def gone(*keys: str) -> None:
        """A step that ran has not found these again, so what an earlier run had found no longer holds."""
        ev.facts = [f for f in ev.facts if f.key not in keys or id(f) not in earlier]

    def step(name, fn):
        if only is not None and name not in only:
            return
        progress.of(printer).start(name)
        try:
            fn()
            ev.note(f"{name} ok")
            printer(f"  ✓ {name}")
        except Exception as e:  # keep going; record the gap
            ev.note(f"{name} failed: {net.in_words(e)}")
            printer(f"  ✗ {name}: {net.in_words(e)}")

    # ---- NID ---------------------------------------------------------------
    inv: dict = {}

    def nid():
        if not d.nid_id:
            raise ValueError("no NID id in project")
        inv.update(nid_api.fetch_inventory(d.nid_id))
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
                ev.add(key=f"nid.{k}", value=inv[k], units="ft" if k == "spillwayWidth" else "", source=src, url=url, method="NID inventory field")

    step("NID inventory", nid)

    def same_reservoir():
        got = SR.found(d, nid_api.query_nearby(lat, lon, SR.WITHIN_MI), inv.get("associatedStructuresCount"))
        gone(SR.FACT)
        if got is not None:
            ev.add(key=SR.FACT, value=got, source="USACE National Inventory of Dams", url=f"{nid_api.BASE}/query", origin="derived",
                   method=f"records within {SR.WITHIN_MI:g} miles with this dam's ID, or with its reservoir's storage", note="; ".join(SR.title(r) for r in got["found"]) or f"{got['count']} counted in the dam's record")

    step("Other dams and dikes at the same reservoir (NID)", same_reservoir)

    state: dict = {"met": []}  # met: the stretches where the flood runs from the dam's own stream, or over land, to the next mapped one
    on_record = OS.on_record(project)
    decided = on_record if (getattr(project, "input_sources", None) or {}).get(f"{RA.PATH}#reviewed") else None  # somebody has looked at it, so it stays as it is
    long, measured = getattr(d, "crest_length_ft", None), (PL.known(ev) or {}).get("length_ft")
    if not long or long == measured:  # no record has the dam's length: until the lidar shows it, the search goes on with the one measured earlier, or with a guess
        long, project, d = None, copy.copy(project), copy.copy(d)
        project.dam, d.crest_length_ft = d, measured or PL.GUESSES_FT[0]

    # ---- the drainage area on record: is it in square miles, and is the stream at the inventory's point the dam's ----
    def in_acres(*records: float) -> None:
        """Go by these records as acres from here on."""
        nonlocal on_record, project, d
        got = state["acres"] = RA.reading(state["near"], d, records[0])
        ev.add(key=RA.ACRES, value=got, units="sq mi", source="USACE National Inventory of Dams; USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=TR.ITEMS, origin="derived",
               method="the area on record, held against the reservoir's volume and the area of every mapped stream near the dam", note=f"{records[0]:,.10g} on record, read as acres: {RA.number(got['sqmi'])} sq mi")
        for f in ev.get(RA.PATH):
            if f.origin != "derived" and f.value in records and f.value != decided:
                f.value, f.method = RA.in_sqmi(f.value), f"{f.method}; {f.value:,.10g} there, read as acres"
        if on_record in records and on_record != decided:
            on_record = RA.in_sqmi(on_record)
            project, d = copy.copy(project), copy.copy(d)  # for the rest of the search. The project itself changes in guided setup
            project.dam, d.drainage_area_sqmi = d, on_record

    def record():
        gone(RA.ACRES, RA.STREAM, RA.FURTHER)
        given = [v for v in dict.fromkeys([on_record, *(f.value for f in ev.get(RA.PATH) if f.origin != "derived")]) if v]
        if not given:
            return
        state["near"] = RA.near(http, lon, lat, getattr(d, "crest_length_ft", None))
        odd = [v for v in given if RA.in_acres(state["near"], d, v)]
        if odd and (river := RA.large_river(http, lon, lat, d, max(odd))):
            state["near"].append(river)
            odd = [v for v in odd if RA.in_acres(state["near"], d, v)]
        if odd:
            in_acres(*odd)
        if on_record and (other := RA.other_stream(state["near"], on_record)):
            state["beside"] = other
        elif on_record and on_record > OS.LARGE_SQMI and "acres" not in state and all(OS.apart(q["sqmi"], on_record) > math.log(RA.FITS) for q in state["near"] if q["at"]) and (far := RA.further(http, lon, lat, on_record)):
            ev.add(key=RA.FURTHER, value=far, units="sq mi; ft from the dam's point", source="USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=TR.ITEMS, origin="derived",
                   method="the next mapped stream within three miles that has the area on record, because none does near the dam's point", note=RA.passes(far).strip())

    step(RECORD_STEP, record)

    # ---- the dam itself in the lidar: the inventory's point can lie on the hillside beside it, or further off -------

    def ground(wider: float = 1.0, sqmi: Optional[float] = None):
        """Where the water runs on the lidar's ground around the dam, as far as a watershed goes that has the area on record, or this one."""
        size = (on_record or sqmi, wider)
        if state.get("size") != size:
            state["drain"], state["size"] = OS.around(http, lon, lat, size[0], getattr(d, "state", None), wider), size
        return state["drain"]

    def in_the_lidar(length_ft: float, height_ft: float, record_ft: Optional[float] = None) -> Optional[dict]:
        """The dam as the lidar shows it: on the mapped stream at the point, on a small one that only the lidar shows, or on another mapped one near by that has the area on record (beside). A large river of that kind comes first.
        record_ft: the dam's length on record, where the line to look with has another. A long dam can stand far from its point."""
        size, st, beside, there, was = (length_ft, height_ft), getattr(d, "state", None), state.get("beside"), None, on_record
        if beside:
            way = PL.stream(http, lon, lat, comid=beside["comid"])
            there = PL.look(http, lon, lat, *size, st, way, RA.far_ft(record_ft or length_ft))
            if there and there["clear"]:
                beside["spot"] = there["stream"]
            if there and there["sure"] and was > OS.LARGE_SQMI:
                return there
        got = PL.look(http, lon, lat, *size, st)
        if (was or 0.0) <= OS.LARGE_SQMI:
            got = OS.find(http, *ground(), lon, lat, *size, was, st, got) or got
        if got and got["sure"]:
            if beside and (spot := crossed(got, height_ft, beside)):  # a long dam crosses both
                beside["spot"] = spot
                return {**got, "stream": spot}
            state.pop("beside", None)
            return got
        if was and was != decided and "near" in state and "acres" not in state and RA.may_be_acres(d, was):  # a stream near the dam happens to have so many square miles
            few = RA.in_sqmi(was)
            dr, to = OS.around(http, lon, lat, few, st)
            small = OS.find(http, dr, to, lon, lat, *size, few, st, None)
            if small and small["sure"] and OS.apart(OS.drains(dr, to, small, *size), few) <= math.log(RA.BORNE_OUT):
                state.pop("beside", None)
                in_acres(was)
                return small
        return max((q for q in (there, got) if q), key=lambda q: q["clear"], default=None)

    def crossed(got: dict, high: float, beside: dict) -> Optional[list]:
        """Where the mapped stream with the area on record passes under this dam, [lon, lat]. The dam can be longer than the line that has found it."""
        way = PL.stream(http, lon, lat, comid=beside["comid"])
        own = None if (spot := PL.under(got, way)) else PL.length(http, got, high, getattr(d, "state", None))
        return PL.under({**got, **own["whole"]}, way) if own and own["length_clear"] else spot

    def of_any_length(high: float) -> Optional[dict]:
        """The dam in the lidar where no record has its length: found with lines of other lengths, measured along its crest, and looked for once more with that length."""
        clear = lambda q: (q["sure"], q["clear"]) if q else (False, False)  # noqa: E731
        got = None
        for guess in PL.GUESSES_FT:
            got = max(got, in_the_lidar(guess, high), key=clear)
            if clear(got)[0]:
                break
        if not got or not (own := PL.length(http, got, high, getattr(d, "state", None))):
            return got
        whole = own.pop("whole")
        return {**max(in_the_lidar(own["length_ft"], high), {**got, **whole}, key=clear), **own}  # of two that show as clearly, the one with the dam's own length

    def with_another_line(was: Optional[dict], known: float, high: float) -> Optional[dict]:
        """The dam in the lidar where a line of the length on record does not show it with its lake (was: the best of those): with lines of other lengths, then as a dam lower than on record, and last on every small stream beside
        the point, because the drainage area on record can be wrong, too."""
        st, beside = getattr(d, "state", None), state.get("beside")
        others = [x for x in PL.GUESSES_FT if abs(x / known - 1.0) >= PL.ALIKE]
        for guess, tall in [*((x, high) for x in others), *((x, PL.LOWER * high) for x in (known, *others))]:
            by_area = "acres" not in state  # and now its watershed has the area on record, read as acres
            got = in_the_lidar(guess, tall, known)
            if got and got["sure"]:
                own, better = PL.length(http, got, tall, st), was and was["clear"] and not PL.same_dam(was, got, high)  # and there is a clear bank without a lake: only the lake on record tells more
                if by_area and "acres" in state or (lake_like(got, tall, 1 / PL.AS_WIDE, PL.AS_WIDE, False) if better or tall < high
                                                    else PL.on_record(got, was, known, high, own) and lake_like(got, tall, PL.POND, math.inf, True)):
                    return PL.kept(got, was, known, high, guess, own, lon, lat)
            if beside:
                state["beside"] = beside
        around = OS.around(http, lon, lat, OS.SMALL_SQMI, st)
        for guess in (known, *others):
            got = OS.find(http, *around, lon, lat, guess, high, None, st, None)
            if got and got["sure"] and lake_like(got, high, 1 / PL.AS_WIDE, PL.AS_WIDE, False):
                spot = beside and crossed(got, high, beside)
                got = PL.kept(got, None, known, high, guess, PL.length(http, got, high, st), lon, lat)
                if spot:
                    beside["spot"] = spot
                    return {**got, "stream": spot}
                state.pop("beside", None)
                return {**got, "alone": True}
        return was

    def lake_like(seen: dict, high: float, least: float, most: float, unknown: bool) -> bool:
        """Whether the lake behind this dam has the size of the one on record, between so many times and so many times of it. unknown: the answer where the lidar or the record has none. With no upper limit the volume at the
        top of the dam may answer, too."""
        lake = RS.look(http, seen, high, float(getattr(d, "surface_area_acres", None) or 0.0), getattr(d, "state", None))
        on = [(lake["rows"][0][1], d.surface_area_acres), *([(lake["rows"][RS.STEPS][2], d.max_storage_acft)] if most == math.inf else [])] if lake else []
        got = [a / b for a, b in on if b]
        return any(least <= x <= most for x in got) if got else unknown

    def place():
        nonlocal lon, lat
        if not getattr(d, "height_ft", None):
            raise ValueError("needs the dam's height")
        high, known = float(d.height_ft), long or next((f.value for f in ev.get("dam.crest_length_ft") if f.value), None)
        got = in_the_lidar(float(known), high) if known else of_any_length(high)
        if known and not (got and (got["sure"] or got["clear"] and got["off_ft"] <= PL.OFF_FT)):
            got = with_another_line(got, float(known), high)
        if got is None:
            raise ValueError("the lidar shows nothing like a dam of this size on the stream near this point")
        if not long and (known or got.get("length_ft")):
            d.crest_length_ft = float(known or got["length_ft"])
        got = PL.as_it_runs(http, got, known, high, getattr(d, "state", None))
        got["off_ft"] = round(PL.off_line_ft(got, lon, lat))
        was = PL.known(ev)
        if was and was.get("used") == "lidar" and PL.far_ft(was["middle"], (lon, lat)) <= PL.SAME_FT:
            got.update(point=was["point"], off_ft=was["off_ft"], used="lidar")  # moved there earlier: keep where it came from
        else:
            far = got["sure"] and got["off_ft"] > PL.OFF_FT
            got["used"] = "lidar" if move and far and getattr(d, "place", None) != "given" else "given"
        if got["used"] == "lidar":
            lon, lat = got["middle"]
        ev.add(key=PL.FACT, value=got, units="lon, lat; ft NAVD88", source="USGS 3DEP lidar (bare earth)", url=PL.URL, origin="derived",
               method="the level line of the crest's length across the mapped stream or one that the lidar shows near the point, within 3,000 ft along it, where the ground falls "
                      "away right below and water or lower ground lies above",
               note=f"{got['off_ft']:,} ft from the point given for the dam"
                    + ("" if got["sure"] else "; a bank of the dam's length, but no lake above it" if got["clear"] else "; not clear everywhere")
                    + (f"; no record has the dam's length, and its crest is {got['length_ft']:,.0f} ft long in the lidar" if got.get("length_ft") else "")
                    + (f"; the crest bends, up to {got['beside_ft']:,} ft away from a straight line" if got.get("beside_ft", 0) > PL.BENDS_FT else "")
                    + (f"; it shows with a line of {got['shown_by_ft']:,.0f} ft, not with one of the length on record, {known:,.0f} ft" if got.get("shown_by_ft", known) != known else "")
                    + (f"; the ground right below it lies {got['drop_ft']:,.0f} ft under its crest, and {high:g} ft are on record as its height" if "shown_by_ft" in got and got["drop_ft"] < 0.5 * high else ""))

    step(PLACE_STEP, place)

    # ---- NLDI: reach, flow path, dams, gages, basin -------------------------
    def at_the_dam() -> int:
        """The number of the stream at the dam, which the first of these steps looks up."""
        if "comid" not in state:
            raise ValueError("needs the stream at the dam (USGS NLDI)")
        return state["comid"]

    def reach():
        # The middle of a long crest, and the inventory's point, can lie on the land of a side stream. The dam's own is the one that passes under the crest
        seen, other = PL.known(ev), next((f.value for f in before if f.key == RA.STREAM), None) if again else state.get("beside")
        if other and not again and not other.get("spot") and on_record <= OS.LARGE_SQMI and not RA.carries(*ground(), lon, lat, on_record, PL.stream(http, lon, lat, comid=other["comid"])):
            other = None
        crest = seen and seen.get("clear") and seen.get("stream") and PL.off_line_ft(seen, lon, lat) <= PL.OFF_FT
        x, y = (other.get("spot") if other else seen["stream"] if crest else None) or (lon, lat)
        c = other["comid"] if other and (again or not other.get("spot")) else S.nldi_comid(http, x, y)["comid"]
        land = next((q for q in state["near"] if q["comid"] == c), None) if other and not again else None
        if land and land["sqmi"] < other["sqmi"] / OS.LIKE:  # the map gives the ground there to a small stream beside it
            c = other["comid"]
        elif land and land["at"]:  # the dam stands below the place where the two join
            other = None
        state["comid"] = state["mapped"] = c
        url = f"{S.NLDI}/comid/position?" + urlencode({"f": "json", "coords": f"POINT({x} {y})"})
        ev.add(key="watershed.nhdplus_comid", value=c, source="USGS NLDI", url=url, method="NHDPlus reach at dam point" if not other else "NHDPlus reach near the dam with the drainage area on record")
        if other and not again:
            at = next(q for q in state["near"] if q["at"])
            ev.add(key=RA.STREAM, value={**other, "comid": c, "record_sqmi": on_record, "point": at, "seen": bool(other.get("spot"))}, units="sq mi; ft from the dam's point", source="USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=TR.ITEMS, origin="derived",
                   method="the mapped stream near the dam that has the area on record, because the one whose land holds the dam's point has not",
                   note=f"{other['name'] or 'a stream without a name'}, {RA.number(other['sqmi'])} sq mi, {other['off_ft']:,} ft from the point; the point lies on the land of {at['name'] or 'a stream without a name'}, {RA.number(at['sqmi'])} sq mi")
        km = reach_mi * 1.609344
        fl, coast = TR.downstream(http, c, km)
        state["coast"], state["no_river"] = bool(coast), bool(coast and not fl)  # the river comes to a shore; the map has none, and the dam's land drains straight to the shore
        fl = fl or coast[:1]
        line = S.flowline_coords(fl)
        state["flowline"], state["pieces"] = line, fl
        state["dm_comids"] = [] if state["no_river"] else [int(f["properties"]["nhdplus_comid"]) for f in fl if f["properties"].get("nhdplus_comid")]
        ev.add(key="watershed.downstream_flowline", value=[[round(x, 6), round(y, 6)] for x, y in line],
               source="USGS NLDI", url=f"{S.NLDI}/comid/{c}/navigation/DM/flowlines?distance={km:.0f}",
               method=f"NHDPlus downstream mainstem, {reach_mi:g} mi" if not coast else "NHDPlus downstream mainstem, down to the shore")

    step("USGS NLDI flow path", reach)

    def basin_on_map() -> dict:
        if "on_map" not in state:
            state["on_map"] = S.nldi_basin(http, state["mapped"])["features"][0]["geometry"]
        return state["on_map"]

    def not_found(said: str) -> None:
        """The lidar does not help to find the dam's own stream. Where the map has none either, the flood's way stays unknown."""
        if not state["no_river"]:
            return ev.note(said)
        ev.facts = [f for f in ev.facts if f.key != "watershed.downstream_flowline"]
        state.update(flowline=[], pieces=[])
        raise ValueError(f"{said}. On the map the land at the dam's point drains straight to the shore, so nobody knows yet which way a flood takes.{RA.passes(ev.first(RA.FURTHER))} Look on the satellite map whether the point is right")

    def own():
        """The map leaves small streams out, and its watersheds go down to the next confluence. Where the lidar shows the dam's own stream or watershed, those count."""
        was, shore = next((f.value for f in before if f.key == OS.FACT), None) if again else None, state["no_river"]
        if not again:
            gone(OS.FACT, OS.LAND, OS.BESIDE)
            sqmi, seen = S.geodesic_area_sqmi(basin_on_map()), PL.dam_at(ev, lon, lat, float(getattr(d, "height_ft", None) or 0.0))
            alone = bool(seen and seen.get("alone"))  # it was found by its lake, on a stream that the area on record does not lead to
            if not on_record and not seen:
                return not_found("no record has the area that drains to the dam, and the lidar does not show the dam, so the watershed and the stream are the map's")
            if not alone and min(on_record or 0.0, sqmi) > OS.LARGE_SQMI:
                return not_found(f"so large a stream as the one on record ({RA.number(on_record)} sq mi) is on the map, and not at the dam's point") if shore else None
            for wider in OS.WIDER:
                got = OS.look(http, *ground(wider, sqmi if sqmi <= OS.LARGE_SQMI else None), lon, lat, seen, float(d.crest_length_ft), float(d.height_ft), on_record, state["pieces"], sqmi, reach_mi, shore)
                if got is not None and (got.line or not got.off_map):
                    break
            if got is None:
                return not_found("the lidar shows neither the dam's own stream nor its watershed as a whole")
            on_paper = None if alone and OS.apart(got.sqmi, on_record) >= math.log(RA.FAR_APART) else on_record  # what is on record is not this dam's watershed then
            if got.off_map and not shore and not OS.believed(got, on_paper, sqmi):
                return ev.note("the lidar shows a stream near the dam that the map does not have, but the dam is more likely on the mapped one")
            if got.off_map and not got.line:
                return not_found("the lidar shows the dam's own stream, which the map does not have, but not where it comes to a mapped one")
            by_lidar = "USGS 3DEP lidar (bare earth)"
            if got.off_map or OS.closer(got, on_paper, sqmi) and (on_paper or OS.agrees(got, state["mapped"], S.nldi_navigate(http, state["mapped"], "UM", "flowlines", 1000.0), lon, lat)):
                state["land"] = got
                ev.add(key=OS.LAND, value={"area_sqmi": round(got.sqmi, 3), "mapped_sqmi": round(sqmi, 3), "polygon": got.land["coordinates"], "path": got.path, "path_ft": round(got.path_ft)}, units="sq mi; lon, lat; ft", source=by_lidar, url=PL.URL, origin="derived",
                       method=f"all cells of the ground, {state['drain'][0].gr.step:.0f} ft wide, whose water comes through the valley above the dam: from every cell on to the lowest ground that it can reach, out of a hollow over the lowest place of its rim",
                       note=(f"{got.sqmi:.2f} sq mi, and the longest way of water in it is {got.path_ft:,.0f} ft; "
                             + ("the map has only the shore there, and no watershed of the dam" if shore else f"the map's watershed goes down to the next confluence and has {sqmi:.2f} sq mi")))
            if not got.off_map:
                if "land" not in state:
                    ev.add(key=OS.BESIDE, value=round(got.sqmi, 3), units="sq mi", source=by_lidar, url=PL.URL, origin="derived", method="the ground whose water comes through the valley above the dam",
                           note=f"beside the map's watershed, which goes down to the next confluence and has {sqmi:.2f} sq mi")
                return
            was = OS.as_fact(http, got)
            ev.facts = [f for f in ev.facts if f.key != RA.STREAM]
            ev.add(key=OS.FACT, value=was, units="lon, lat; miles below the dam", source=f"{by_lidar}; USGS NLDI and NHDPlus V2", url=PL.URL, origin="derived",
                   method=f"the way of water over the lidar's ground from the foot of the dam to the {'shore' if shore else 'first stream'} of the national map (NHDPlus V2)",
                   note=f"the map does not have the dam's own stream. It {OS.comes_to(was['into'])}")
        if was is None:
            return
        state.update(own=was, flowline=[tuple(p) for p in was["line"]], dm_comids=was["comids"], comid=was["into"]["comid"], met=[was["into"]])
        for key, value in (("watershed.nhdplus_comid", state["comid"]), ("watershed.downstream_flowline", [[round(x, 6), round(y, 6)] for x, y in was["line"]])):
            f = next(f for f in reversed(ev.facts) if f.key == key)
            f.value, f.method = value, f.method + f"; the dam's own stream is not on the map and {'runs there' if was['into']['into'] == 'shore' else 'comes to it'}, by the lidar"

    if state.get("flowline"):
        step(OWN_STEP, own)

    def overland():
        was = next((f.value for f in before if f.key == "downstream.overland"), None) if again else None
        if again and was is None:
            return  # the full search has looked already
        if was and was["comids"][:len(state["dm_comids"])] == state["dm_comids"]:  # the same stream as in the full search
            way = OV.Way(**{k: was[k] for k in ("line", "comids", "last", "stretches", "holds")})
        else:
            way = OV.follow(http, state["flowline"], state["dm_comids"], lon, lat, reach_mi, OV.water_acft(d), d.state)
        if way is None:
            return gone("downstream.overland")
        state.update(flowline=[tuple(p) for p in way.line], dm_comids=way.comids, last=way.last)
        state["met"] = state["met"] + [x for x in way.stretches if x["comid"]]
        said = OV.in_words(way)
        ev.add(key="downstream.overland", value={k: getattr(way, k) for k in ("stretches", "holds", "comids", "last")} | {"line": [[round(x, 6), round(y, 6)] for x, y in way.line]}, units="river miles below the dam", origin="derived",
               source="USGS 3DEP lidar; USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=PL.URL,
               method=(f"the way of water over the lidar's ground in cells of {OV.CELL_FT:g} ft: from the end of the mapped stream always on from the lowest cell that it has reached, out of a hollow over its lowest rim, until it comes to a "
                       "mapped stream that leads on, or to a lake or a hollow that takes in the whole flood"), note=f"the flood runs over land {said}" if said else "the mapped stream runs into a lake that takes in the whole flood")
        path = next(f for f in reversed(ev.facts) if f.key == "watershed.downstream_flowline")
        path.value, path.method = [[round(x, 6), round(y, 6)] for x, y in way.line], path.method + (f"; over land {said}, by the lidar" if said else "")
        if way.holds:
            h = way.holds
            state["held"] = {"river_mile": h["river_mile"], "in_reach": True, "tidal_from_mile": None}
            ev.add(key="downstream.lake_level_navd88_ft", value=h["level_ft"], units="ft NAVD88", origin="derived", source="USGS 3DEP lidar", url=PL.URL,
                   method="the level at which this water would hold the whole reservoir and " + f"{OV.STORM_FT:g} ft of water from all of the dam's watershed",
                   note=f"{OV.LAKE if h['lake'] else OV.HOLLOW}: {h['acft']:,} ac-ft of water stand on {h['acres']:,} acres then")

    if state.get("flowline") and reach_mi - S.length_below(state["flowline"], lon, lat) >= OV.LEAST_MI:
        step(OVERLAND_STEP, overland)
    elif state.get("flowline"):
        gone("downstream.overland")

    def on_the_way(what: str) -> list[dict]:
        """The dams or gages on the way of the flood."""
        first = [] if state.get("own") or state.get("no_river") else S.nldi_navigate(http, at_the_dam(), "DM", what, reach_mi * 1.609344)  # those on another stream above the place where the dam's own comes to it are none of ours
        later = [f for x in state["met"] for f in S.nldi_navigate(http, x["comid"], "DM", what, (reach_mi - x["to_mile"]) * 1.609344)]  # on the streams that the flood comes to later, from there on down
        near = lambda f: (f.get("geometry") or {}).get("type") != "Point" or S.miles_below(state["flowline"], lon, lat, *f["geometry"]["coordinates"][:2])[1] <= ON_IT_FT  # noqa: E731
        return ([f for f in first if near(f)] if state.get("coast") else first) + [f for f in later if near(f)]  # from a river's mouth the map goes on along the shore

    def dams():
        comid = at_the_dam()
        km = reach_mi * 1.609344
        line = state.get("flowline") or []
        for mode, key, dist in (("DM", "watershed.downstream_dams", km), ("UM", "watershed.upstream_dams", 80.0)):
            fs = on_the_way("ref_dams") if mode == "DM" else [] if state.get("own") or state.get("no_river") else S.nldi_navigate(http, comid, mode, "ref_dams", dist)
            fs = [f for f in fs if not _self_dam(f, lon, lat, d.name)]
            items = []
            for f in fs:
                p = f["properties"]
                it = {"name": p.get("name"), "id": p.get("identifier"), "uri": p.get("uri")}
                g = f.get("geometry") or {}
                if g.get("type") == "Point":
                    it["longitude"], it["latitude"] = (round(float(v), 6) for v in g["coordinates"][:2])
                    if mode == "DM" and line:
                        it["river_mile"] = round(S.miles_below(line, lon, lat, *g["coordinates"][:2])[0], 2)
                items.append(it)
            ev.add(key=key, value=items, source="USGS NLDI / geoconnex reference dams",
                   url=f"{S.NLDI}/comid/{comid}/navigation/{mode}/ref_dams?distance={dist:.0f}",
                   method=f"dams on the {'downstream' if mode == 'DM' else 'upstream'} mainstem within {dist:.0f} km")

    step("Dams on the mainstem (up/downstream)", dams)

    def gages():
        comid = at_the_dam()
        fs = on_the_way("nwissite")
        ev.add(key="watershed.downstream_gages",
               value=[{"id": f["properties"].get("identifier"), "name": f["properties"].get("name"), "uri": f["properties"].get("uri")} for f in fs],
               source="USGS NLDI / NWIS", url=f"{S.NLDI}/comid/{comid}/navigation/DM/nwissite?distance={reach_mi * 1.609344:.0f}",
               method="USGS streamgages downstream (calibration / validation)")

    step("USGS gages downstream", gages)

    def borne_out(sqmi: float, by: str, there: bool) -> None:
        if f := next(iter(ev.get(RA.ACRES)), None):
            RA.measured(f.value, sqmi, by, there)

    def basin():
        at_the_dam()
        got, comid = state.get("land"), state["mapped"]
        if got:
            state["basin"] = got.land
            borne_out(got.sqmi, "the lidar", got.dam is not None)
            ev.add(key="dam.drainage_area_sqmi", value=round(got.sqmi, 2 if got.sqmi >= 1 else 3), units="sq mi", source="USGS 3DEP lidar (bare earth)", url=PL.URL, origin="derived", method="all ground whose water comes through the valley above the dam",
                   note=("the national map has only the shore there, and no watershed of the dam" if state.get("no_river") else
                         f"the watershed of the national map goes down to the next confluence below the dam's point and has {S.geodesic_area_sqmi(basin_on_map()):.2f} sq mi"))
            return
        if state.get("no_river"):
            raise ValueError("the national stream map has no watershed for this dam. The land at its point drains straight to the shore")
        state["basin"] = basin_on_map()
        a = S.geodesic_area_sqmi(state["basin"])
        line = state.get("flowline")
        borne_out(a, "the national map", bool(line) and S.miles_along(line, lon, lat)[1] <= OS.FAR_FT)
        ev.add(key="dam.drainage_area_sqmi", value=round(a, 2 if a >= 1 else 3), units="sq mi", source="USGS NLDI basin",
               url=f"{S.NLDI}/comid/{comid}/basin?f=json", origin="derived",
               method="geodesic area of the NHDPlus upstream basin at the dam reach (reach outlet, may slightly exceed the dam)")

    step("Drainage area from NHDPlus basin", basin)
    whose = "the dam's watershed in the lidar" if state.get("land") else "the NHDPlus basin"

    # ---- watershed length and land slope, for the SCS lag time ---------------
    def length_slope():
        comid, got = at_the_dam(), state.get("land")
        fx = FL.of(http, comid, state.get("basin"), getattr(d, "state", None), True, state["drain"][0].gr if "drain" in state else None) if not got else {"total_ft": 0.0, "by": "map"}
        L = fx["total_ft"]
        gone("hydrology.hydraulic_length_ft")
        if got:
            ev.add(key="hydrology.hydraulic_length_ft", value=round(got.path_ft, -1), units="ft", source="USGS 3DEP lidar (bare earth)", url=PL.URL, origin="derived", method="the longest way of water from the divide down to the dam, over the lidar's ground")
        elif fx["by"] == "lidar":
            ev.add(key="hydrology.hydraulic_length_ft", value=L, units="ft", source="USGS 3DEP lidar (bare earth); USGS NLDI basin", url=PL.URL, origin="derived",
                   method="the longest way of water from the divide down to the end of the mapped stream's piece at the dam, over the lidar's ground inside the NHDPlus basin (NEH 630 Ch. 15)",
                   note=f"by the map alone it would be {fx['map_ft']:,.0f} ft: its main stem, and from there on to the divide" if fx["map_ft"] else "")
        elif fx["by"] == "formula":
            ev.add(key="hydrology.hydraulic_length_ft", value=L, units="ft", source="NRCS NEH 630 Ch. 15, eq. 15-5", url="https://damtoolbox.org/images/2/20/NEH15.pdf", origin="derived", method="209 times the acres of the watershed to the power of 0.6",
                   note=f"the map gives {fx['map_ft'] or 0:,.0f} ft, which does not go with the size of the watershed, and the lidar did not help: {fx['failed']}")
        elif L:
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
               method=f"mean land slope at {len(slopes)} grid points in {whose} (30 m differences)")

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
               method=f"area-weighted SCS curve number (ARC II) at {c.points} grid points in {whose}: the TR-55 "
                      "Table 2-2 value for the NLCD class and the SSURGO hydrologic soil group at each point (dominant "
                      "soil group of the map unit; dual groups use D, undrained). Table in config/curve_numbers.yaml",
               note=c.summary())
        ev.add(key="watershed.land_cover_pct", value={k: round(v, 1) for k, v in c.land_cover_pct.items()}, units="%",
               source=cover, url=address, origin="derived",
               method=f"share of {c.points} grid points in {whose}")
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
        high = float(getattr(d, "height_ft", None) or 0.0)
        seen = PL.dam_at(ev, lon, lat, high)
        like = lambda ca: ca if PL.same_crest(PL.known(ev), ca.crest_elev_ft, high) else like_the_dam(ca, high)  # noqa: E731  (two ways to the same crest are right against the height on record)
        if seen:
            ca, where = _on_the_line(z, seen, float(d.crest_length_ft)), "on the crest that the lidar shows"
            flow = PL.down(seen)
        else:
            flow, where = flow_direction(line, lon, lat), "at the NID point"
            ca = like(analyze_crest(z, lon, lat, flow, d.crest_length_ft))
        first_problems = list(ca.problems)
        if not ca.resolved and not seen:
            places = crest_candidates(line, lon, lat, flow)
            with ThreadPoolExecutor(max_workers=5) as pool:  # five places at a time; the first that resolves is taken
                for k in range(0, len(places), 5):
                    some = places[k:k + 5]
                    hit = next(((c2, q[3]) for c2, q in zip(pool.map(
                        lambda q: like(analyze_crest(z, q[0], q[1], flow, d.crest_length_ft)), some), some) if c2.resolved), None)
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
        toe = "that is the water below the dam, and the streambed lies deeper" if ca.toe_is_water else \
              "ground or water at the toe (lidar does not see below water)"
        ev.add(key="dam.toe_surface_navd88_ft", value=round(ca.toe_elev_ft, 1), units="ft NAVD88", source=src, url=url,
               origin="derived", method="lowest lidar return 50 to 600 ft downstream of the crest", note=toe)
        ev.add(key="dam.crest_above_toe_ft", value=round(ca.crest_above_toe_ft, 1), units="ft", source=src, url=url,
               origin="derived", method="lidar crest minus the lowest lidar return downstream",
               note="lidar cannot see the streambed under water or the foundation, and a stream can go on falling below the dam")
        end = foot(ca, high)
        if end is not None:
            ev.add(key="dam.crest_above_foot_ft", value=round(end[0], 1), units="ft", source=src, url=url, origin="derived",
                   method="lidar crest minus the ground where the dam's downstream face ends: from there on it falls less than half as steeply",
                   note=f"{end[1]:.0f} ft down from the crest; a LOWER BOUND on the dam height, because the dam goes deeper where the streambed lies under water or beside this profile")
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

    # ---- how much water stands behind the dam at every level from the lake up to its top ----------------------
    def volume():
        seen = PL.dam_at(ev, lon, lat, float(getattr(d, "height_ft", None) or 0.0), ev.first("dam.crest_elev_navd88_ft"))
        ev.facts = [f for f in ev.facts if f.key != RS.FACT]
        if not seen:
            if PL.known(ev) is None and net.unanswered(ev.failed().get(PLACE_STEP, "")):
                raise ValueError("needs the dam's place in the lidar")
            line = PL.known(ev) or {}
            raise ValueError(f"the crest that the lidar shows lies {line['off_ft']:,} ft from the point given for the dam, and nothing is measured before it is settled which of the two is right" if line.get("clear") else
                             "the lidar doesn't show the line of the dam clearly enough to measure what stands behind it")
        if seen.get("water_ft") is None and (getattr(d, "normal_storage_acft", None) or 0.0) > RS.DRY * (getattr(d, "max_storage_acft", None) or 0.0):
            raise ValueError("the lidar shows no lake behind the dam, and the record has one")
        ca = state.get("crest")
        if ca is not None and ca.resolved and ca.crest_elev_ft > seen["crest_ft"] + 1.0:  # the line follows the lake's shore, and the profiles across it show the bank that stands higher
            seen = {**seen, "crest_ft": round(ca.crest_elev_ft, 1)}
        if seen.get("water_ft") is not None and seen["crest_ft"] - seen["water_ft"] < RS.LEAST_ROOM_FT:
            raise ValueError("the lidar shows the lake at the level of the dam's crest, so there is no ground between the two to measure")
        got = RS.look(http, seen, float(d.height_ft), float(getattr(d, "surface_area_acres", None) or 0.0), getattr(d, "state", None))
        if got is None:
            raise ValueError("the lidar doesn't show where the water behind the dam would end")
        ev.add(key=RS.FACT, value=got, units="ft NAVD88; acres; ac-ft above the lake", source="USGS 3DEP lidar (bare earth)", url=RS.URL, origin="derived",
               method="the ground that drains to the lake and lies below the water, at levels from the lake up to the top of the dam", note=RS.said(got))

    step("Reservoir's volume by level (USGS 3DEP lidar)", volume)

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
            rm, off = S.miles_below(line, lon, lat, mx, my)
            if off > 2000 or rm <= 0:  # not on our flow path, or above the dam
                continue
            rows.append({"xs": at.get("XS_LTR"), "stream": at.get("WTR_NM"), "river_mile": round(rm, 3),
                         "wsel_1pct_ft": round(S.feet(at, "WSEL_REG"), 2), "datum": at.get("V_DATUM"), "stream_stn": at.get("STREAM_STN"),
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
        found = TR.find_side_streams(http, state.get("dm_comids") or [], line, lon, lat, state.get("last"), state["met"])
        streams, lands = found["side_streams"], {}
        if state.get("own") and not any(t.get("then") for t in streams if t["river_mile"] == state["own"]["into"]["to_mile"]):  # the mapped stream begins above the place where the dam's own comes to it, and brings its own water there
            x, by = state["own"]["into"], state["own"]["beside"] or OS.by_the_map(http, state["own"])
            if by and by["sqmi"] >= TR.MIN_SQMI:
                lands[x["comid"]] = by
                streams.append({"name": x["name"] or "Unnamed tributary", "comid": x["comid"], "river_mile": x["to_mile"], "mouth": x["upper"][-1], "line": x["upper"], "drainage_area_sqmi": round(by["sqmi"], 2),
                                "mainstem_area_above_sqmi": round(x["sqmi"], 2), "receiving_river": by["sqmi"] > x["sqmi"], "mean_flow_cfs": by["mean_flow_cfs"]})
                streams.sort(key=lambda t: t["river_mile"])
        state["mainstem_names"] = found.get("mainstem_names") or []

        def inputs(t: dict) -> dict:
            try:
                if t["comid"] in lands:
                    return {"basin_area_sqmi": t["drainage_area_sqmi"], "hydraulic_length_ft": lands[t["comid"]]["path_ft"], **TR.land_inputs(http, lands[t["comid"]]["land"])}
                return TR.basin_inputs(http, t["comid"])
            except Exception as e:  # keep the stream listed; the hydrology gate says it was not modeled
                return {"error": net.in_words(e)}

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
                       "to the divide (over the lidar's ground where the map's is unusual for the area), 3DEP land slope and NLCD/SSURGO curve number, as for the dam's watershed"),
               note=(f"{len(streams)} side streams, {total:.1f} sq mi in all; the mainstem drains "
                     f"{found['reach_end_area_sqmi']:.1f} sq mi at the end of the reach"))
        ev.add(key="downstream.mainstem_names", value=state["mainstem_names"], source="USGS NHDPlus V2 (GNIS names)",
               url=TR.ITEMS, origin="derived", method="stream names of the mainstem flowlines below the dam")
        ev.add(key="downstream.reach_end_area_sqmi", value=found["reach_end_area_sqmi"], units="sq mi",
               source="USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=TR.ITEMS, origin="derived",
               method=f"total drainage area of the last mainstem flowline within {reach_mi:g} mi")
        end = state["river_end"] = state.get("held") or found["river_end"]
        if end and found["shore"] and end["tidal_from_mile"] is None and not TD.by_the_lakes(*line[-1]):
            end["tidal_from_mile"] = end["river_mile"]  # it runs into the sea, but the map does not mark the tide on its last piece
        tidal = end is not None and end["tidal_from_mile"] is not None
        gone(*(["downstream.river_end"] if end is None else []), *(["downstream.lake_level_navd88_ft"] if end is None or tidal else []),
             *([] if tidal else ["downstream.high_tide_navd88_ft", "downstream.open_water"]))
        if end:
            to = ("reaches the sea" if end["tidal_from_mile"] is not None else "runs into one of the Great Lakes" if found["shore"] else "runs into water or low ground that takes in the whole flood," if state.get("held") else
                  "ends on the map, in a lake without an outlet, in one of the Great Lakes or where it sinks into the ground,")
            ev.add(key="downstream.river_end", value=end, units="river miles below the dam", source="USGS NHDPlus V2 (Hydrologic Geospatial Fabric)", url=TR.ITEMS, origin="derived",
                   method="the mainstem's last flowline (terminalfl), its length to there (pathlength) and the flowlines that the tide reaches (tidal)",
                   note=f"the river {to} {end['river_mile']:g} mi below the dam" + (f"; the tide comes up to mile {end['tidal_from_mile']:g}" if end["tidal_from_mile"] is not None else ""))

    step("Side streams below the dam (NHDPlus)", side_streams)
    if "mainstem_names" not in state:
        state["mainstem_names"] = ev.first("downstream.mainstem_names") or []
        state["river_end"] = ev.first("downstream.river_end")

    # ---- where the stream comes out into tidal water, and how high the sea stands there ---------------
    state.setdefault("open_water", ev.first("downstream.open_water"))

    def open_water():
        state["open_water"] = got = TD.open_water(http, state["flowline"], lon, lat, ends, TD.high_tide(http, *mouth[:2]), d.state)
        gone("downstream.open_water")
        if got is None:
            return ev.note("no open tidal water along the reach")
        got["name"] = TD.whose(got, ev.first("downstream.side_streams") or [])
        ev.add(key="downstream.open_water", value=got, units="river miles below the dam; ft", origin="derived", source="USGS 3DEP lidar", url=PL.URL,
               method=(f"ground under the tide's upper quarter, at least {TD.WIDE_FT:g} ft wide in every direction, along {TD.ON_MI:g} mi or more of the stream's mapped line; its width across the narrowest way off the "
                       f"shore and every {TD.EVERY_MI:g} mi from there, looked at up to {TD.FAR_FT:,.0f} ft to each side"),
               note=f"the stream comes out into {'the tidal ' + got['name'] if got['name'] else 'open tidal water'} {got['river_mile']:g} mi below the dam, which is {got['widths'][0][1]:,.0f} ft wide or more there")

    def tide():
        there = state.get("open_water")
        place = "where the stream comes out into open tidal water" if there else "the end of the river's mapped line"
        got = TD.high_tide(http, *(there["at"] if there else mouth[:2]))
        most = f"; the highest water on record there is {got['highest_ft']:g} ft NAVD88" + (f" ({got['highest_on']})" if got["highest_on"] else "") if got["highest_ft"] is not None else ""
        ev.add(key="downstream.high_tide_navd88_ft", value=got["high_tide_ft"], units="ft NAVD88", origin="derived", source="NOAA CO-OPS tidal datums", url=got["url"],
               method="mean higher high water (MHHW) less NAVD88, both above the station's zero",
               note=f"station {got['station']} {got['name']}, {got['miles']:g} mi from {place}" + (f"; mean over {got['epoch']}" if got["epoch"] else "") + most)

    def lake():
        got = TD.great_lake(S.dep_sampler(http), *mouth[:2])
        if got is None:
            return ev.note("the river's end lies at the level of none of the Great Lakes")
        k, seen = got
        ev.add(key="downstream.lake_level_navd88_ft", value=k.high_ft, units="ft NAVD88", origin="derived", source="U.S. Army Corps of Engineers, ordinary high water marks of the Great Lakes", url=TD.LAKES_URL,
               method="ordinary high water mark of the lake whose level the lidar shows at the end of the river's mapped line. It is given on IGLD 1985, which stands on the same leveling as NAVD88 and differs from it by a few tenths of a foot at most there",
               note=f"{k.name}: its low water datum is {k.low_ft:g} ft, and the lidar shows {seen:.1f} ft at the river's end")

    ends, mouth = state.get("river_end") or {}, (state.get("flowline") or [()])[-1]
    if ends.get("tidal_from_mile") is not None and mouth:
        step("Where the stream comes out into open tidal water (lidar, NOAA)", open_water)
        step("High tide where the river reaches the sea (NOAA)", tide)
    elif ends.get("in_reach") and mouth and not state.get("held") and TD.by_the_lakes(*mouth[:2]):
        step("Whether the river runs into one of the Great Lakes (lidar, Corps of Engineers)", lake)

    # ---- other dams that could fail with this one (cascade.py): their NID records ----------
    def downstream(rows: list[dict], how: str, note: str) -> None:
        ev.add(key="watershed.cascade_downstream", value=rows, origin="derived", source="USACE National Inventory of Dams; USGS NLDI", url=f"{nid_api.BASE}/query",
               method=f"dams on the flow path below (NLDI and NID), {how}", note=note)

    def other_dams():
        from .. import cascade as C
        from . import dams as DM

        dn, up = ev.first("watershed.downstream_dams") or [], ev.first("watershed.upstream_dams") or []
        basin = state.get("basin")
        if basin is None and again and state.get("comid"):
            kept = ev.first(OS.LAND)
            basin = {"type": "Polygon", "coordinates": kept["polygon"]} if kept else basin_on_map()
        on_path = lambda x, y: S.nldi_comid(http, x, y)["comid"] in (state.get("dm_comids") or [])  # noqa: E731
        below, above = DM.find(d, state.get("flowline") or [], dn, up, basin, reach_mi, state.get("mainstem_names") or [],
                               on_path)
        state["below"] = below
        said = getattr(project, "cascade_dams", None) or {}
        if not ev.get("watershed.cascade_downstream"):  # which of them the breach flood overtops comes with the places below the dam. Should that step fail, they are still asked about
            downstream([C.overlay(C.before_the_flood(r), said.get(r["key"])) for r in below], "their NID records", f"{len(below)} dams, {sum(1 for r in below if C.sizeable(r))} sizeable")
        ev.add(key="watershed.cascade_upstream", value=[C.screen_upstream(C.overlay(r, said.get(r["key"])), d) for r in above], origin="derived",
               source="USACE National Inventory of Dams; USGS NLDI", url=f"{nid_api.BASE}/query",
               method=("dams on the upstream mainstem (NLDI) and NID dams inside the watershed, each with its NID record; "
                       "screened for a cascade failure (openeap/cascade.py): its reservoir released into this one, this "
                       "dam's breach peak with that volume added"),
               note=f"{len(above)} dams, {sum(1 for r in above if C.sizeable(r))} sizeable")

    step("Sizeable dams up- and downstream (NID)", other_dams)

    # ---- downstream locations: crossings, buildings, critical facilities --------------------
    def locations():
        nonlocal project
        from .. import cascade as C
        from . import downstream as DS

        line = state.get("flowline")
        if not line:
            raise ValueError("needs the NHDPlus flow path below the dam")
        seen = RS.of(ev, d, getattr(project, "datum_offset_ft", None))
        own_vol = max(float(d.max_storage_acft or d.normal_storage_acft or 0.0), RS.at(seen[0], RS.top_of_dam(d)) if seen else 0.0)  # what the lidar shows, where the record has less or nothing
        if not (d.height_ft and own_vol):
            raise ValueError(NO_VOLUME)
        project = with_what_was_measured(project, ev)
        above = C.failing(project, ev, "upstream")  # the engineer said these fail into the reservoir
        vol = own_vol + sum(C.storage(r) for r in above)
        regs = C.own_peaks(d, vol)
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
                if atlas14.missing(d.state):
                    return None
                return atlas14.parse_csv(http.get_text(atlas14.URL, {"lat": d.latitude, "lon": d.longitude, "data": "depth",
                                                                     "units": "english", "series": "pds"}))

            side, side_basis, _ = DS.flood_day_side_flows(project, streams, ddf_loader=ddf)
            side = [t for t in side if t["river_mile"] <= reach_mi]
        z = S.dep_sampler(http, saved=samples)

        def flood_with(domino: list[dict]) -> dict:
            return DS.screening_flood(z, line, lon, lat, {k: v[0] for k, v in regs.items()}, reach_mi, volume_acft=vol, base_cfs=base, side_flows=side, cascade=domino,
                                      to_the_end=bool((state.get("river_end") or {}).get("in_reach")), also=state["open_water"]["widths"][0][0] if state.get("open_water") else None)

        flood = flood_with([])
        # the dams on the way, from the top down: each meets the flood of the failures above it
        said = getattr(project, "cascade_dams", None) or {}
        domino: list[dict] = []
        screened = []
        volume = vol
        there = state.get("below") or []
        mine = [r for r in C.failing(project, ev, "downstream") if r.get("by_hand") and r.get("river_mile") is not None
                and r["key"] not in {x["key"] for x in there}]
        for r in sorted([*there, *mine], key=lambda r: r["river_mile"]):
            if not r.get("by_hand"):  # those that the engineer entered stay in project.yaml
                r = C.overlay(r, said.get(r["key"]))
                r = C.screen_downstream(r, *DS.flood_at(flood, r["river_mile"]), volume, flood["sections"][-1]["river_mile"])
                screened.append(r)
            if r["include"] and C.usable(r):
                domino.append(_failing_dam(C, r))
                volume += C.storage(r)
                flood = flood_with(domino)
        if state.get("below") is not None:
            downstream(screened, "each with its NID record; screened for a cascade failure (openeap/cascade.py): the routed breach flood and the storm flow arriving there against the spillway capacity "
                       "and the storage above normal pool", f"{len(screened)} dams, {sum(1 for r in screened if r['ask'])} likely overtopped by the breach flood")
        flood["cascade"] = ([{"key": r["key"], "name": r.get("name") or r["key"], "position": "upstream",
                              "volume_acft": round(C.storage(r))} for r in above] + flood["cascade"])
        secs = flood["sections"]
        open_ = sum(1 for x in secs if not x["bounded"])
        ev.add(key="downstream.screening_flood", value=flood, units="ft NAVD88, cfs", origin="derived",
               source="USGS 3DEP lidar cross sections; " + ("breach peak-flow regression" if len(regs) > 1 else "FERC's ranges for the breach"), url=f"{S.DEP}/getSamples",
               method=(f"{len(secs)} lidar sections across the NHDPlus flow path (from RM {secs[0]['river_mile']:g}, at most 0.25 mi apart to "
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
                errors.append(f"the bridges are missing, {net.in_words(e)}")
            ev.add(key="downstream.road_crossings", value=xs, origin="derived",
                   source="U.S. Census Bureau TIGER/Line roads and railroads (TIGERweb); FHWA National Bridge "
                          "Inventory (BTS NTAD)", url=f"{DS.TIGER}",
                   method="public roads and railroads that cross the NHDPlus flow path below the dam, with the NBI "
                          "bridge at each crossing",
                   note=f"{len(xs)} crossings")
            found += [{k: v for k, v in x.items() if k in DownstreamStructure.model_fields} for x in xs]  # the road's line and its bridges stay in the research
        except Exception as e:  # noqa: BLE001
            errors.append(f"the road crossings are missing, {net.in_words(e)}")
        try:
            fac = DS.facilities(http, cor, flood, z)
            ev.add(key="downstream.critical_facilities", value=fac, origin="derived",
                   source="USGS National Structures Dataset (The National Map)", url=DS.NSD,
                   method="schools, hospitals, fire/EMS, police, prisons, post offices, town halls, courthouses, "
                          "campgrounds and railroad stations inside the screening corridor",
                   note=f"{len(fac)} facilities")
            found += fac
        except Exception as e:  # noqa: BLE001
            errors.append(f"the schools, hospitals and other important places are missing, {net.in_words(e)}")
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
            errors.append(f"the homes and other buildings are missing, {net.in_words(e)}")
        try:
            pc = DS.parcels(http, cor, flood, d.state)
            record_parcels(ev, pc, d)
            if pc["source"] and pc["covered"] is None:
                ev.note(f"Tax parcels: {pc['source']}: {pc['note']}")
                printer(f"  ! Tax parcels: {pc['source']} did not answer; asked again when the maps are built")
        except Exception as e:  # noqa: BLE001
            errors.append(f"the tax parcels are missing, {net.in_words(e)}")
        found = DS.unique_names(sorted(found, key=lambda x: x["river_mile"]))
        ev.add(key="downstream.locations", value=found, origin="derived",
               source="Census TIGER/Line, FEMA USA Structures, USGS National Structures Dataset, in a 3DEP screening "
                      "corridor", url=DS.USA_STRUCTURES,
               method="road and rail crossings, critical facilities and building groups below the dam, by river mile",
               note=f"{len(found)} locations" + (f"; not found: {'; '.join(errors)}" if errors else ""))
        if errors:
            raise ValueError("; ".join(errors))

    step(LOCATIONS_STEP, locations)

    # ---- footprints and the road network around the flood: which homes it reaches and which it cuts off --------
    step("Homes and road access around the flood", lambda: homes_and_access(project, ev, http, state.get("flowline"), samples))
    # a fact this run wrote again replaces the earlier run's, even if its source or URL changed since; facts from
    # steps that failed this time, and the web agent's and the engineer's facts, stay
    fresh = {(f.key, f.origin) for f in ev.facts if id(f) not in earlier and f.origin in ("official_api", "derived")}
    ev.facts = [f for f in ev.facts if id(f) not in earlier or (f.key, f.origin) not in fresh]
    if samples and kept is not None:
        kept.parent.mkdir(parents=True, exist_ok=True)
        write_text(kept, json.dumps(samples))
    if only is None:
        ev.collector = COLLECTOR_VERSION
    ev.note("official-source collection finished")
    return ev


def with_what_was_measured(project, ev: EvidenceLog):
    """The project for the rest of the search: with the drainage area that the search has measured, where the dam's record has none."""
    sqmi = next((f.value for f in ev.get(RA.PATH) if f.origin == "derived"), None)
    if sqmi is None or getattr(project.dam, "drainage_area_sqmi", None) is not None:
        return project
    project, dam = copy.copy(project), copy.copy(project.dam)
    project.dam, dam.drainage_area_sqmi = dam, sqmi
    return project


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
    off, by = RS.tie(ev, d) or (None, "")
    if off is not None and project.datum_offset_ft is None:
        ev.propose("datum_offset_ft", off, (f"The levels in the lidar are tied to the project's: {by}. " if by else "The lidar crest tied to the project top of dam gives the NAVD88 offset; ") +
                   ("The HEC-RAS model stands on it." if by else "needed to compare with FEMA."),
                   [k for k in ("project.datum_offset_ft", "reservoir.water_surface_navd88_ft") if ev.get(k)])
    pool = ev.first("reservoir.water_surface_project_datum_ft")
    if pool is not None and (pool < d.streambed_elev_ft - 5.0 or RS.pool(ev, d)[1]):  # no water stands behind a dam below its foot, and one level can't be counted on: the gate intake.normal_pool_assumed says why
        pool = None
    normal = d.normal_pool_elev_ft
    how = "project normal pool"
    if normal is None and d.normal_storage_acft > 0:
        from ..hydrology import Reservoir

        r = Reservoir(d.model_copy(deep=True))
        normal = None if r.normal_pool_assumed else r.storage_elev(d.normal_storage_acft)
        how = "normal pool that the volumes on record point to"
    if pool is not None and normal is None:
        ev.propose("dam.normal_pool_elev_ft", round(pool, 1), f"Nothing on the record tells where the normal pool stands; on the lidar date it stood at {pool:.1f} ft "
                   "(project datum, tied through the dam crest).", ["reservoir.water_surface_navd88_ft", "project.datum_offset_ft"])
    elif pool is not None and normal is not None and abs(pool - normal) > 3.0:
        ev.propose("dam.normal_pool_elev_ft", round(pool, 1),
                   f"Pool on the lidar date ({pool:.1f} ft on the project datum, tied through the dam crest) differs from "
                   f"the {how} ({normal:.1f} ft) by more than 3 ft; confirm the normal pool and the stage-storage curve "
                   "(record drawings or a bathymetric survey).",
                   ["reservoir.water_surface_navd88_ft", "project.datum_offset_ft"])
    shape = ev.first(RS.FACT)
    if shape is not None and not d.stage_storage:
        got = RS.of(ev, d, off if project.datum_offset_ft is None else project.datum_offset_ft)
        if got is not None:
            rows, below = got
            ev.propose("dam.stage_storage", rows, f"The lidar shows how much water stands behind the dam at each level above the lake: {RS.at(rows, RS.top_of_dam(d)):,.0f} acre-feet up to the top of the dam, where the record "
                       f"has {d.max_storage_acft:,.0f}. Below the lake: {below}.", [RS.FACT])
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
