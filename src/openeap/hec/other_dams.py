"""Other dams on the stream below this one, inside the HEC-RAS model.

Research finds them in the national inventory, and the engineer says for each one whether it fails too (cascade.py). This file finds the dam in the lidar and gives it its spillway in the model, and
where it fails too its reservoir and its own breach. The breach starts when the water reaches the top of that dam, so HEC-RAS itself shows whether the flood overtops it.

The lidar shows the water of a reservoir and not its floor, and HEC-RAS cannot let out water that is not in the terrain. So the floor is dug as deep as the storage on record asks for, and the reservoir
fills before the flood starts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from ..breach import NAMES, rigid_kind
from . import banks, large_river

FT_PER_MI = 5280.0
SQFT_PER_ACRE = 43560.0
NEAR_FT = 1200.0  # so far along the stream from the inventory's point the dam is looked for: one point in five is more than 300 ft off
LENGTHS, HEIGHTS = (1.0, 0.6, 0.35, 0.2), (1.0, 0.7)  # of the dam on record: a long dam has low ends, and the ground at its foot can have risen
SHORTEST_FT = 120.0
LIKE, CLOSE_FT = (0.65, 1.6), 300.0  # as high as this against the record it is that dam: 0.69 to 1.03 at most of 30. A low one right at the inventory's point can be higher than on record,
LEAST_LIKE, LEAST_WATER = 0.4, 0.3  # and one with this much of the water on record behind it lower: 0.55 of 45 ft in Oklahoma, where the ground below it lies high
CLEAR_FT = 300.0  # below the foot of this dam no other one is looked for
WATER_FT = 0.3  # lidar shows still water level within this
LEAST_ACRES = 0.1  # a smaller pool is no reservoir
FAR_UP_FT = 12000.0  # a reservoir below another dam is not longer
NEAR_DAM_FT = 800.0  # the water of a reservoir shows this close to its dam,
LEVEL_SHARE = 0.12  # and is this much of the ground there
AT_TOP_FT, FLAT_FT, FLAT_SHARE = 0.3, 0.05, 0.6  # a lake can stand as high as the top of its dam: up to so much over it, with so large a part of its cells within so little of one level, as only water in lidar is
SAME, ASIDE = "the same dam as another one on the list", "it stands on a side stream"  # why a dam is not in the model, though nothing is missing there
OVER_LAKE_FT = 1.0  # water runs over such a dam all the time, so it does not fail before the flood stands so much higher
STEEPEST = 1.0  # the shore under water falls no faster than this,
FACE = 0.4  # and the dam's own face like this: 1 ft in 2.5
BODY = 3.0  # the foot of a dam lies no further from its crest than so many times its height
STREAM_FT = 40.0  # as wide as this the way goes on from there to the stream
UNDER_FT = 0.2  # HEC-RAS wants the ground a little lower than the bottom of a breach
RISE_FT_HR, FILL_HR = 8.0, (2.0, 12.0)  # a reservoir fills so fast before the clock starts, within these times
RAMP = 0.75  # HEC-RAS lets the flows grow over the first half of that time and holds them over the second
WAVE_FT = 0.3  # a dam that the storm alone overtops fails when the breach flood has brought the water up by this much more


@dataclass
class Found:
    """A dam across the stream, on the terrain's datum."""
    bank: banks.Bank
    s: float  # feet below the first dam, along the river
    crest: float  # the top of the dam beside the stream
    toe: float  # the lowest ground right below it
    away_ft: float  # from the inventory's point


def find(gr, valley, at: np.ndarray, height_ft: float, length_ft: Optional[float], first: float, end: float, acres: Optional[float] = None) -> Optional[Found]:
    """The dam near the inventory's point, where it stands across the stream between `first` and `end` feet below this dam. None where the lidar shows none: it can stand on a side stream.
    valley: ras1d.Valley; acres: of its reservoir, on record."""
    from ..research import find_dam

    river, sta = valley.river, valley.sta
    s0 = float(LineString(river).project(Point(at)))
    keep = (sta >= max(first, s0 - NEAR_FT - 300.0)) & (sta <= min(end, s0 + NEAR_FT + 300.0))
    if keep.sum() < 2:
        return None
    ground = lambda q: gr.at(np.asarray(q) + at)  # noqa: E731
    long = float(length_ft or 6.0 * height_ft)
    for part in dict.fromkeys(max(x * long, SHORTEST_FT) for x in LENGTHS):
        for high in HEIGHTS:
            got = find_dam.find(ground, river[keep] - at, part, high * height_ft)
            if got is not None and got.clear and got.away_ft <= NEAR_FT:
                f = _bank(gr, valley, at, got, part, height_ft)
                return f if _like(gr, f, height_ft, acres) else None
    return None


def _like(gr, f: Found, height_ft: float, acres: Optional[float]) -> bool:
    """Whether the bank that was found is the dam on record, and not that of a road close by."""
    share = (f.crest - f.toe) / height_ft
    if share >= LIKE[0]:
        return share <= LIKE[1] or f.away_ft <= CLOSE_FT
    water = water_behind(gr, f.bank, f.toe) if share >= LEAST_LIKE else None
    return water is not None and water.acres >= LEAST_WATER * (acres or 5.0)


def _bank(gr, valley, at: np.ndarray, got, length: float, height_ft: float) -> Found:
    """The crest of the dam from one valley side to the other."""
    down = np.array(got.down)
    left = np.array([-down[1], down[0]])
    p = at + np.array([got.x, got.y])
    angle = math.atan2(down[1], down[0])
    s = float(LineString(valley.river).project(Point(p)))
    reach = [float(np.clip(1.3 * np.interp(s, valley.k, valley.half[side]) + 200.0, length / 2 + abs(got.middle_ft), 3000.0)) for side in ("left", "right")]
    line = np.array([p + (got.middle_ft + length / 2) * left, p + (got.middle_ft - length / 2) * left])
    pts, i = banks.on_the_map(line, p, angle, *reach)
    crest = banks.ridge(gr, pts, i)
    x, z, _ = banks.profile(gr, crest)
    way = LineString(crest)
    t = x - float(way.project(Point(crest[i])))
    near = np.abs(t - _toward(crest, left, got.middle_ft)) <= max(0.3 * length, 40.0)
    top = float(np.nanmedian(z[near])) if np.isfinite(z[near]).any() else got.crest_ft
    toe = _toe(gr, valley, crest, i, s, max(got.drop_ft, 0.6 * height_ft), top)
    return Found(banks.Bank(crest, i, angle, top - toe, top, toe, 0.0), s, top, toe, got.away_ft)


def _toward(crest: np.ndarray, left: np.ndarray, middle: float) -> float:
    """The crest's middle as a distance along its line from the stream."""
    return -middle if (crest[-1] - crest[0]) @ left < 0 else middle


def _toe(gr, valley, crest: np.ndarray, i: int, s: float, drop: float, top: float) -> float:
    """The lowest ground along the stream between the foot of the dam and as far again."""
    far = np.arange(1.0 * drop, 4.0 * drop + 60.0, 10.0)
    across = np.arange(-60.0, 61.0, 10.0)
    low = []
    for x in far:
        p, a = valley.stream_at(s + x)[0], valley.heading(s + x)
        z = gr.at(p + across[:, None] * np.array([-math.sin(a), math.cos(a)]))
        if np.isfinite(z).any() and LineString(crest).distance(Point(p)) >= 0.9 * drop:
            low.append(float(np.nanmin(z)))
    return min(min(low, default=top - drop), top - 0.5 * drop)


# ------------------------------------------------------------------ the reservoir behind it


@dataclass
class Pool:
    """The still water that the lidar shows behind a dam. rows, cols: its cells in the terrain."""
    level: float
    rows: np.ndarray
    cols: np.ndarray
    acres: float


def water_behind(gr, bank: banks.Bank, toe: float) -> Optional[Pool]:
    """The reservoir's surface in the lidar: level ground that comes up to the dam from above. None where the ground behind the dam is dry.
    A lake can stand at the top of its dam, which is its spillway then: Ravine Lake in New Jersey runs over all 315 ft of it. Only ground as level as water counts there, and only where nothing lower is a lake."""
    return _level_water(gr, bank, -0.2) or _level_water(gr, bank, AT_TOP_FT, FLAT_SHARE)


def _level_water(gr, bank: banks.Bank, over_ft: float, flat: float = 0.0) -> Optional[Pool]:
    """over_ft: how far over the top of the dam the lake may stand; flat: the least share of its cells within FLAT_FT of its level."""
    from scipy.ndimage import label

    down, crest, p = np.array([math.cos(bank.angle), math.sin(bank.angle)]), LineString(bank.line), bank.line[bank.at]
    r, c, n = int((gr.y1 - p[1]) / gr.step), int((p[0] - gr.x0) / gr.step), int(FAR_UP_FT / gr.step)
    r0, r1, c0, c1 = max(r - n, 0), min(r + n, gr.z.shape[0]), max(c - n, 0), min(c + n, gr.z.shape[1])
    win = gr.z[r0:r1, c0:c1]
    low = np.isfinite(win) & (win < bank.level + over_ft) & ~_raster(crest.buffer(1.5 * gr.step, cap_style="flat"), gr, r0, c0, win.shape)
    # the ground right above the dam
    y, x = np.mgrid[0:win.shape[0], 0:win.shape[1]]
    dx, dy = gr.x0 + (x + c0 + 0.5) * gr.step - p[0], gr.y1 - (y + r0 + 0.5) * gr.step - p[1]
    up, side = -(dx * down[0] + dy * down[1]), np.abs(dy * down[0] - dx * down[1])
    close = low & (up > 0.0) & (up <= NEAR_DAM_FT) & (side <= min(0.5 * crest.length, NEAR_DAM_FT))
    least = LEAST_ACRES * SQFT_PER_ACRE / gr.step**2
    if close.sum() < least:
        return None
    z = win[close]
    count, edges = np.histogram(z, np.arange(math.floor(z.min()) - 0.1, math.ceil(z.max()) + 0.3, 0.1))
    three = np.convolve(count, np.ones(3), "same")
    k = int(three.argmax())
    if three[k] < max(least, LEVEL_SHARE * len(z)):
        return None
    level = float(np.median(z[np.abs(np.digitize(z, edges) - 1 - k) <= 1]))  # of the same three steps: the flat water that lidar writes can stand right on the edge of one
    pieces = label(low & (np.abs(win - level) <= WATER_FT))[0]
    here = np.bincount(pieces[close & (pieces > 0)])
    rows, cols = np.nonzero(pieces == int(here.argmax())) if len(here) else ((), ())
    if len(rows) < least or (np.abs(win[rows, cols] - level) <= FLAT_FT).mean() < flat:
        return None
    return Pool(level, rows + r0, cols + c0, len(rows) * gr.step**2 / SQFT_PER_ACRE)


def _raster(shape, gr, r0: int, c0: int, size: tuple[int, int]) -> np.ndarray:
    """Which cells of a window of the terrain a shape covers."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    return rasterize([shape], size, transform=from_origin(gr.x0 + c0 * gr.step, gr.y1 - r0 * gr.step, gr.step, gr.step), all_touched=True, dtype="uint8").astype(bool)


def dig(gr, bank: banks.Bank, pool: Pool, toe: float, acft: float) -> float:
    """Give the reservoir a floor under the water that the lidar shows, so that it holds so many acre-feet below that level. The floor falls from the shore, along the face of the dam, and along the valley
    toward the dam, where it comes down to the ground below the dam. Returns what it holds then: less than asked for where even steep shores do not make it deep enough."""
    from scipy.ndimage import distance_transform_edt

    r0, c0 = pool.rows.min() - 1, pool.cols.min() - 1
    size, crest, free = (int(pool.rows.max() - r0 + 2), int(pool.cols.max() - c0 + 2)), LineString(bank.line), max(bank.level - pool.level, 0.0)
    on = np.zeros(size, bool)
    on[pool.rows - r0, pool.cols - c0] = True
    on |= _raster(crest.buffer(free / FACE + 3 * gr.step), gr, r0, c0, size)  # the dam is no shore
    shore = distance_transform_edt(on)[pool.rows - r0, pool.cols - c0] * gr.step
    x, y = gr.x0 + (pool.cols + 0.5) * gr.step, gr.y1 - (pool.rows + 0.5) * gr.step
    face = np.maximum(FACE * shapely.distance(crest, shapely.points(x, y)) - free, 0.0)
    p = bank.line[bank.at]
    up = -((x - p[0]) * math.cos(bank.angle) + (y - p[1]) * math.sin(bank.angle))
    deep = max(pool.level - toe, 1.0)
    share = np.clip(1.0 - up / max(float(np.percentile(up, 98)), 1.0), 0.0, 1.0)  # 1 at the dam, 0 at the upper end
    each = gr.step**2 / SQFT_PER_ACRE
    floor = lambda q, bend: np.minimum(np.minimum(q * shore, face), deep * share**bend)  # noqa: E731 - feet under the water
    holds = lambda q, bend: float(floor(q, bend).sum()) * each  # noqa: E731
    bend = 1.0
    if holds(STEEPEST, bend) < acft:  # a floor that stays low further up the valley
        a, b = 0.0, 1.0
        for _ in range(30):
            bend = (a + b) / 2
            a, b = (a, bend) if holds(STEEPEST, bend) < acft else (bend, b)
        bend = a
    a, b = 0.0, STEEPEST
    for _ in range(40):
        q = (a + b) / 2
        a, b = (q, b) if holds(q, bend) < acft else (a, q)
    gr.z[pool.rows, pool.cols] = pool.level - floor(b, bend)
    return holds(b, bend)


# ------------------------------------------------------------------ among the banks across the valley


KIND = "dam"  # what roads.Road calls it
GROUP = "Other dams below this one"
ASIDE_FT = 600.0  # an inventory point further from the stream than this, with no dam across the stream, belongs to a side stream
SPILLS_FT = 3.0  # a spillway begins to flow this far below the top of its dam at least,
SPILLS_SHARE = 0.2  # or this share of the dam's height
WEIR = 2.6  # HEC-RAS's coefficient for water over a bank


def below(run, miles: float) -> list[dict]:
    """The other dams on the stream down to the end of the model, with what the engineer said about each (cascade.rows)."""
    from .. import cascade as C

    return [r for r in C.rows(run.project, run.evidence()) if r["position"] == "downstream" and r.get("height_ft") and _placed(r) and (r.get("river_mile") is None or 0 < r["river_mile"] <= miles + 0.25)]


def _placed(r: dict) -> bool:
    return bool(r.get("river_mile")) or r.get("latitude") is not None and r.get("longitude") is not None


def identity(rows: list[dict]) -> list:
    """What the search in the lidar depends on."""
    return [[r["key"], *(r.get(k) for k in ("latitude", "longitude", "river_mile", "height_ft", "crest_length_ft", "surface_area_acres"))] for r in rows]


def among(gr, way, rows: list[dict], to, roads: list, first: float, end: float) -> tuple[list, list[dict]]:
    """The banks across the valley with the other dams among them, and the dams that the lidar does not show. A road on the top of a dam goes, and so does the bank that no map names: the dam stands
    there. way: ras_scene.Way; to: from longitude and latitude to the terrain's projection."""
    from .ras1d import Valley
    from .ras_cover import channel_line
    from .road_ground import lowest
    from .roads import APART_FT, Road

    valley = Valley(way.river, channel_line(gr, way.river), way.secs, gr, 0.3, 0.0)
    river, out, gone = LineString(way.river), [], []
    for r in rows:
        if r.get("latitude") is not None and r.get("longitude") is not None:
            at = np.array(to.transform(float(r["longitude"]), float(r["latitude"])))
        else:
            at = shapely.get_coordinates(river.interpolate(float(r["river_mile"]) * FT_PER_MI))[0]
        name = str(r.get("name") or r["key"])
        got = find(gr, valley, at, float(r["height_ft"]), r.get("crest_length_ft"), first + CLEAR_FT, end, r.get("surface_area_acres"))
        if got is None or any(LineString(k.crest).distance(LineString(got.bank.line)) < 1.0 and abs(k.s - got.s) < APART_FT for k in out):
            off = river.distance(Point(at))
            why = SAME if got is not None else ASIDE if off > ASIDE_FT else "the lidar shows no dam across the stream there"
            gone.append({"key": r["key"], "name": name, "mile": round(float(river.project(Point(at))) / FT_PER_MI, 2), "why": why})
            continue
        b, p = got.bank, got.bank.line[got.bank.at]
        q = Road(_key(r["key"]), name, KIND, round(got.s, 1), (float(p[0]), float(p[1])), b.angle, round(b.height, 1), round(b.level, 2), round(b.bed, 2), crest=[(round(float(x), 1), round(float(y), 1)) for x, y in b.line],
                 mid=b.at)
        q.over, q.low_ft = lowest(gr, q, *(float(np.interp(got.s, valley.k, valley.half[side])) for side in ("left", "right")))
        x, z, _ = banks.profile(gr, b.line)
        water = water_behind(gr, b, got.toe)
        q.dam = {"key": r["key"], "away_ft": round(got.away_ft), "low_cfs": round(float((WEIR * np.clip(b.level - z, 0.0, None) ** 1.5)[np.isfinite(z)].sum() * 5.0)),
                 "water": None if water is None else round(water.level, 2), "acres": None if water is None else round(water.acres, 1), "over": bool(water is not None and water.level > b.level - 0.2)}
        out.append(q)
    kept = [k for k in roads if not any(LineString(k.crest).distance(LineString(q.crest)) < APART_FT / 2 and abs(k.s - q.s) < 2 * APART_FT for q in out)]
    return sorted([*kept, *out], key=lambda k: k.s), gone


def _key(key: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


# ------------------------------------------------------------------ on the list of variables


@dataclass
class Fails:
    """The breach of another dam, and the water behind it. Levels are on the project's elevations."""
    trigger: float  # its breach starts when the water gets here
    bottom: float
    width: float  # at its bottom
    slope: float
    hours: float
    coef: float
    pool: Optional[float]  # the still water before the flood; None: dry
    acft: float  # below that level
    toe: float
    crest: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None  # its line in the terrain and its levels every few feet along that, from before the breach's way was cut (the terrain's datum)
    water: Optional[Pool] = None  # what the lidar shows behind it
    holds: float = 0.0  # acre-feet below the pool, with the floor that OpenEAP has given it
    starts: dict[str, float] = field(default_factory=dict)  # the level that begins its breach in each flood
    waits: bool = True  # with its breach for the flood from this dam, where the storm alone runs over it before


def var(r, name: str) -> str:
    return f"cascade_{r.key}_{name}"


def add(s, run, rows: list) -> None:
    """The variables of the other dams in the model: the spillway of each, and the breach and the reservoir of those that fail too."""
    from .. import cascade as C

    rows = [r for r in rows if r.kind == KIND]
    if not rows:
        return
    s.group = GROUP
    have = {r["key"]: r for r in C.rows(run.project, run.evidence())}
    for r in rows:
        x = have.get(r.dam["key"], {})
        name = r.name
        nid = {"source": "National Inventory of Dams"} if not x.get("edited") and not x.get("by_hand") else {"source": "project.yaml"}
        deep = r.level - r.bed
        fails = x.get("state") == "fails"
        point = "the place that was entered" if x.get("by_hand") else "the inventory's point"
        where = (f"It stands {r.dam['away_ft']:,} ft from {point}. " if r.dam["away_ft"] > 300 else "") + (
            f"The lidar shows its top at {r.level:,.1f} ft, {deep:.0f} ft above the stream below it" + (f", and its water at {r.dam['water']:,.1f} ft over {r.dam['acres']:g} acres. " if r.dam["water"] is not None else ", and no water behind it. "))
        s.input(f"cascade_dams.{r.dam['key']}.include", f"{name}, river mile {r.mile:g}: does it fail too?",
                where + ("Its breach starts when the flood reaches its top, so HEC-RAS shows whether that happens." if fails else
                         ("" if x.get("include") is False else "Nobody has said yet whether it fails too, so it holds for now. ") + "The flood gets past it over its spillway and its top."), computed=False, kind="yesno", unsaid=True)
        cap = float(x.get("max_discharge_cfs") or 0.0)
        pool = r.dam["water"] if r.dam["water"] is not None else r.bed + 0.25 * deep
        if runs_over(r):  # HEC-RAS works out what goes over the whole dam, and the discharge on record is the same water
            q = s.add(var(r, "spillway_cfs"), f"{name}: what gates or pipes let out beside the water over its top", 0.0, "The lidar shows its lake as high as the top of the dam, so the whole dam is its spillway, and HEC-RAS works out what runs "
                      "over it." + (f" The {cap:,.0f} cfs on record are that water." if cap else "") + f" A number here counts from {OVER_LAKE_FT:g} ft over the lake on.", units="cfs", low=0, high=5e6, source="lidar")
        else:
            q = s.add(var(r, "spillway_cfs"), f"{name}: what its spillway lets out with the water at the top of the dam", cap, ("The largest discharge on record. " if cap else "No discharge is on record. ")
                      + ("What low places along its top let out, which the lidar shows, counts as a part of it." if r.dam["low_cfs"] > max(0.02 * cap, 20.0) else "0: the water gets past only over its top."), units="cfs", low=0, high=5e6, **nid)
        if q > 0:
            s.add(var(r, "spillway_ft"), f"{name}: water level at which its spillway begins to flow (project elevation)", round(max(pool, r.level - max(SPILLS_SHARE * deep, SPILLS_FT)), 1),
                  "The still water in the lidar, or, where the dam has much room above that, a level in the upper part of the dam. Enter the real crest of the spillway if you have it.", units="ft", low=-1000, high=30000, source="assumed")
        if not fails:
            if r.dam["water"] is not None and s.get("method") == "1d":
                _storage(s, r, x, nid, "the water that the lidar shows", " HEC-RAS's 1D solver can break off where a lake is only a film of water over flat ground.", advanced=True)
            continue
        b = next((c for c in run.record.get("cascade.dams") or [] if c["key"] == r.dam["key"]), None)
        if b is None:
            e = C.geometry(x)
            b = {"bottom_width_ft": e.bottom_width_ft, "z": e.z, "tf_hr": e.tf_hr, "method": e.method}
        method = {"source": NAMES.get(str(b["method"]), str(b["method"]))}
        arch = rigid_kind(x.get("dam_type")) == "arch"
        if runs_over(r):
            s.add(var(r, "trigger_ft"), f"{name}: water level at which it starts to fail (project elevation)", round(max(r.level, r.dam["water"]) + OVER_LAKE_FT, 1), f"{OVER_LAKE_FT:g} ft over the lake. Its water runs over the whole dam all the "
                  "time, so the top of the dam can't be the level at which it fails. Enter a better one if you know how deep a flood it can take.", units="ft", low=-1000, high=30000, source="assumed")
        else:
            s.add(var(r, "trigger_ft"), f"{name}: water level at which it starts to fail (project elevation)", round(r.level, 1), "The top of the dam beside the stream, in the lidar. FERC and FEMA take a dam that is overtopped to fail.",
                  units="ft", low=-1000, high=30000, source="lidar")
        s.add(var(r, "waits"), f"{name}: in the design flood it fails when the flood from this dam arrives", True, "The storm alone can run over it hours before this dam fails. Its reservoir would then be empty when the flood comes, "
              "and the flood below it would look smaller. So it holds until then, which is the worst case. No: it fails as soon as the water is at the level above.", kind="yesno", source="OpenEAP default", advanced=True)
        s.add(var(r, "bottom_ft"), f"{name}: bottom of its breach (project elevation)", round(max(r.bed, r.level - float(x["height_ft"])) + 0.1, 1), "The lowest ground right below the dam, in the lidar.", units="ft", low=-1000, high=30000, source="lidar")
        s.add(var(r, "bottom_width_ft"), f"{name}: width of its breach at the bottom", float(round(b["bottom_width_ft"], 1)), "Worked out from its height and storage. The breach stage of OpenEAP asks you to approve it.", units="ft", low=0, high=5000, **method)
        s.add(var(r, "side_slope"), f"{name}: side slope of its breach (horizontal to 1 vertical)", float(b["z"]), "Goes with the width.", low=0, high=10, **method)
        s.add(var(r, "formation_hr"), f"{name}: time its breach takes to form", float(round(b["tf_hr"], 3)), "Goes with the width.", units="hr", low=0.05, high=48, **method)
        s.add(var(r, "weir_coef"), f"{name}: weir coefficient of its breach", 3.1 if arch else 2.6, "HEC's manual gives 3.1 to 3.3 for a concrete arch dam." if arch else "HEC's value for earth, gravity and masonry dams.", low=1.0,
              high=4.0, advanced=True)
        if r.dam["water"] is not None:
            s.add(var(r, "pool_ft"), f"{name}: water level in its reservoir before the flood (project elevation)", r.dam["water"], "The level water that the lidar shows.", units="ft", low=-1000, high=30000, source="lidar")
            _storage(s, r, x, nid, "that level")


def _storage(s, r, x: dict, nid: dict, below: str, why: str = "", **more) -> None:
    """What the reservoir of another dam holds before the flood: the bed under the lidar's water is dug as deep as this asks for (prepare). x: its record."""
    normal = float(x.get("normal_storage_acft") or 0.0)
    s.add(var(r, "storage_acft"), f"{r.name}: what its reservoir holds below {below}", normal or round(max(r.dam["acres"] * (r.dam["water"] - r.bed) / 3.0, 0.1), 1), ("The normal storage on record." if normal else
          "A third of its area times its depth at the dam: no normal storage is on record.") + " The lidar shows the water and not the bed under it, so OpenEAP digs the bed as deep as this asks for." + why, units="ac-ft", low=0, high=5e6,
          **(nid if normal else {"source": "assumed"}), **more)


def runs_over(r) -> bool:
    """Whether the lake of another dam (roads.Road) stands as high as its top in the lidar, so that water runs over all of it at any time."""
    return bool(r.dam.get("over"))


def way(s, run, reach, r):
    """What stands in the model where another dam does. s: the list of variables, which gets those of this dam where the lidar has only just shown it."""
    from .roads import Way

    if var(r, "spillway_cfs") not in s.values():
        add(s, run, [r])
    v = s.values()
    q = float(v.get(var(r, "spillway_cfs")) or 0.0)
    fails = var(r, "trigger_ft") in v
    pool = v.get(var(r, "pool_ft"), r.dam["water"])
    start = float(pool) if pool is not None else r.bed + 1.0
    spills = max(float(v.get(var(r, "spillway_ft"), start)), start)
    top = max(r.level, start + OVER_LAKE_FT) if runs_over(r) else r.level
    river = own_flow(reach, r, v)
    parts = {"kind": KIND, "curve": spillway(start, spills, top, max(q - (0.0 if runs_over(r) else r.dam["low_cfs"]), 0.0), river)}
    if not runs_over(r):
        parts["spillway"] = start, spills, top, q, river
    if not fails and v.get(var(r, "storage_acft")):  # in 1D
        parts["lake"] = float(v[var(r, "storage_acft")])
    said = f"{'fails too, when the water reaches ' + format(float(v[var(r, 'trigger_ft')]), ',.1f') + ' ft' if fails else 'holds'}: " + (f"its spillway lets out {q:,.0f} cfs with the water at the top of the dam" if q else "the water gets past over its top")
    own = Fails(*(float(v[var(r, n)]) for n in ("trigger_ft", "bottom_ft", "bottom_width_ft", "side_slope", "formation_hr", "weir_coef")), None if pool is None else float(pool),
                float(v.get(var(r, "storage_acft")) or 0.0), r.bed, waits=bool(v.get(var(r, "waits"), True))) if fails else None
    by = "you" if any(k.startswith(f"cascade_{r.key}_") for k in s._own) else "the National Inventory of Dams and the lidar"
    return Way(r, "structure", parts=parts, said=said, by=by, guesses=[], dam=own)


def own_flow(reach, r, v: dict) -> float:
    """What the river brings to that dam before the flood: what comes from this dam, and the own flow of all the streams that join on the way. In Indiana (IN00578) a creek runs into a river, and 14 miles further down stands Lake
    Lemon Dam. Only the creek's 6 cfs had a way out there, so HEC-RAS began every flood with that lake full to the top of its dam, 16 ft over the water that the lidar shows."""
    return max(float(v.get("pilot_cfs") or 0.0) + float(v.get("sunny_inflow_cfs") or 0.0), reach.mean_flow, 1.0) + sum(large_river.own_flow(t) for t in reach.within(reach.side_streams, r.mile))


def beside_its_top(way, sta: np.ndarray, z: np.ndarray, off: float) -> list[tuple[float, float]]:
    """What the spillway of another dam lets out in a 1D model, beside the water over its top (sta, z: that top as it stands in the model): what is on record, less what this top lets over with the water that high. The low places that
    `among` has counted along the dam's line need not stand in there: a cross section ends where the ground is high. Past the end of Lake Lemon Dam the line crosses an arm of its own lake, as if 103,640 cfs got out there, and the
    33,500 cfs of its spillway had no place in the model at all."""
    if (said := way.parts.get("spillway")) is None:
        return []
    start, spills, top, q, river = said
    return spillway(start, spills, top, max(q - _over(top + off, sta, z), 0.0), river)


def _over(level: float, sta: np.ndarray, z: np.ndarray) -> float:
    """What runs over a dam's top at this level."""
    return WEIR * float((np.clip(level - z, 0.0, None) ** 1.5 * np.gradient(sta)).sum())


def spillway(start: float, spills: float, top: float, q: float, river: float) -> list[tuple[float, float]]:
    """(level, flow) of the ways out of a reservoir below the top of its dam. From the still water up it lets out what the river brings; from `spills` on the spillway adds its own flow, q at the top."""
    low = max(1.5 * river, 1.0)
    out = [(start, 0.0), (start + 0.5, low)]
    if q > 0 and spills < top - 0.2:
        for h in (*np.linspace(0.0, top - spills, 7), top - spills + 2.0, top - spills + 5.0):
            level, flow = spills + h, low + q * (max(h, 0.0) / (top - spills)) ** 1.5
            if level > out[-1][0] + 0.05:
                out.append((level, flow))
    if out[-1][0] < top + 5.0:
        out.append((top + 5.0, out[-1][1] + 0.1))
    return [(round(float(a), 2), round(float(b), 1)) for a, b in out]


# ------------------------------------------------------------------ in the ground and in the plans


def prepare(gr, river: np.ndarray, crests: list, off: float) -> list[tuple[Pool, np.ndarray]]:
    """Make the ground ready for the other dams. One that fails too gets a floor for its reservoir and the way of the breach through the dam. One that holds gets the floor in 1D only: a 2D model would have to fill the reservoir
    first, and one that starts empty takes a part of the flood away. In 1D the water stands at the spillway from the start, and without a floor that is a film of an inch or two over flat ground, with the river's own few cfs in it. At
    a dam in Ohio HEC-RAS broke off there with every solver and time step, 45 minutes into the run and long before the storm. crests: (roads.Way, its crest line, the number of the point at the stream), as road_ground.shape gives them;
    off: the terrain's datum over the project's. Returns the lakes of those that hold, each with its ground as the lidar has it: see put_back."""
    from .ras_cover import channel_line
    from .road_ground import profile

    stream, held = None, []
    for w, line, i in crests:
        f, r = w.dam, w.road
        if f is None and "lake" not in w.parts:
            continue
        toe, top = r.bed + off, r.level + off
        bank = banks.Bank(line, i, r.angle, r.height, top, toe, 0.0)
        if f is None:
            if (lake := water_behind(gr, bank, toe)) is not None:
                held.append((lake, gr.z[lake.rows, lake.cols].copy()))
                dig(gr, bank, lake, toe, w.parts["lake"])
            continue
        f.crest = (line, *profile(gr, line))
        if f.pool is not None and f.acft > 0:
            f.water = water_behind(gr, bank, toe)
            if f.water is not None:  # the storage is for the level on the list, which can be another one than the lidar shows
                more = (f.water.level - off - f.pool) * f.water.acres
                f.holds = dig(gr, bank, f.water, min(toe, f.bottom + off - UNDER_FT), max(f.acft + more, 0.1)) - more
        stream = channel_line(gr, river) if stream is None else stream
        _cut(gr, LineString(stream), bank, f, off)
    return held


def put_back(gr, held: list[tuple[Pool, np.ndarray]]) -> None:
    """The lakes of the dams that hold as they were, once the cross sections have their floor: the maps tell how deep a flood stands over a lake, and not how deep the lake is."""
    for lake, z in held:
        gr.z[lake.rows, lake.cols] = z


def _cut(gr, stream: LineString, bank: banks.Bank, f: Fails, off: float) -> None:
    """The way of the breach through the dam in its final shape, and on to the stream. A breach in a 2D mesh lets water from the cells above the dam into those below it, and there the dam's own slopes
    stand in the way; in 1D the sections above and below the dam can stand on them. The crest stays a wall: HEC-RAS takes its levels from the structure."""
    p, down = bank.line[bank.at], np.array([math.cos(bank.angle), math.sin(bank.angle)])
    bottom, half = f.bottom + off - UNDER_FT, f.width / 2
    high = max(bank.level - bottom, 1.0)
    far, s = BODY * high + 30.0, stream.project(Point(p))
    on = shapely.get_coordinates(shapely.line_interpolate_point(stream, np.arange(s + far, s + far + high + 60.0, 10.0)))
    path = LineString([p + far * down, *on])
    wide = half + f.slope * high
    c = np.vstack([p - far * down, shapely.get_coordinates(path)])
    r0, r1 = (int(np.clip((gr.y1 - y) / gr.step, 0, gr.z.shape[0])) for y in (c[:, 1].max() + wide, c[:, 1].min() - wide))
    c0, c1 = (int(np.clip((x - gr.x0) / gr.step, 0, gr.z.shape[1])) for x in (c[:, 0].min() - wide, c[:, 0].max() + wide))
    win = gr.z[r0:r1 + 1, c0:c1 + 1]
    y, x = np.mgrid[r0:r0 + win.shape[0], c0:c0 + win.shape[1]]
    dx, dy = gr.x0 + (x + 0.5) * gr.step - p[0], gr.y1 - (y + 0.5) * gr.step - p[1]
    beside = np.abs(dy * down[0] - dx * down[1])
    rises = lambda d: np.where(d <= 0, 0.0, d / f.slope if f.slope > 0 else np.inf)  # noqa: E731
    floor = np.where(np.abs(dx * down[0] + dy * down[1]) <= far, bottom + rises(beside - half), np.inf)
    d = shapely.distance(path, shapely.points(gr.x0 + (x + 0.5) * gr.step, gr.y1 - (y + 0.5) * gr.step))
    floor = np.minimum(floor, np.where(d <= STREAM_FT / 2 + 2 * high, bottom + np.maximum(d - STREAM_FT / 2, 0.0) / 2.0, np.inf))
    win[:] = np.where(np.isfinite(win), np.minimum(win, floor), win)


def standing(f: Fails, line: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The levels of a dam's crest at distances x along another line close to it, as they were before the breach's way was cut."""
    crest, s, z = f.crest
    return np.interp(shapely.line_locate_point(LineString(crest), shapely.line_interpolate_point(LineString(line), x)), s, z)


def fill(gr, link, mesh, cell: float):
    """The line in the deepest part of a failing dam's reservoir through which the water comes in that stands there before the flood. None where the lidar shows no water, or where it is outside the mesh."""
    from .ras_files import Inflow

    f = link.way.dam
    if f.water is None or f.holds <= 0:
        return None
    r = link.way.road
    down = np.array([math.cos(r.angle), math.sin(r.angle)])
    left = np.array([-down[1], down[0]])
    p = np.column_stack([gr.x0 + (f.water.cols + 0.5) * gr.step, gr.y1 - (f.water.rows + 0.5) * gr.step])
    deep = f.water.level - gr.z[f.water.rows, f.water.cols]
    clear = shapely.contains_xy(mesh.buffer(-1.5 * cell), *p.T) & (shapely.distance(LineString(link.line), shapely.points(p)) >= 1.5 * cell)
    if not clear.any():
        return None
    m = p[np.flatnonzero(clear)[np.argmax(deep[clear])]]
    line = np.array([m + k * cell * left for k in (0.75, 0.0, -0.75)])
    return Inflow(f"Fill {link.name}"[:32], line)


def hours_to_fill(links: list) -> float:
    """How long the reservoirs fill before the clock starts."""
    return round(max((float(np.clip((k.way.dam.pool - k.way.dam.bottom) / RISE_FT_HR, *FILL_HR)) for k in links), default=0.0), 1)


def before(sc, hours: float) -> tuple[float, dict[str, tuple[int, np.ndarray]]]:
    """(the hours of settling before the clock starts, the flows that fill the reservoirs meanwhile and stop when it does) for a 2D plan. hours: how long the flows of the plan are written."""
    have = {i.name: next(k for k in sc.links if i.name == f"Fill {k.name}"[:32]) for i in sc.fills}
    t = hours_to_fill(list(have.values()))
    return t, {n: (1, np.r_[k.way.dam.holds * SQFT_PER_ACRE / (RAMP * t * 3600.0), np.zeros(int(math.ceil(hours * 60)))]) for n, k in have.items()}


def breach(f: Fails, starts: float, at: float, off: float, ground: float, progression: str):
    """The breach of another dam for the plan. starts: the water level that begins it; at: its middle along the structure; ground: the higher one of the lowest ground above and below the dam."""
    from .ras_files import Breach

    return Breach(round(at, 1), f.width, round(max(f.bottom + off, ground + 0.1), 2), f.slope, f.slope, False, f.hours, f.coef, round(starts + off, 2), progression=progression)


def carries(way, q: float, off: float, node=None) -> float:
    """The level (project's elevations) at which another dam passes q over its spillway and its top. node: how it stands in a 1D model (road_files.Node)."""
    levels, flows = np.array(node.curve if node is not None and node.curve else way.parts["curve"], float).T
    s, z = way.dam.crest[1:] if node is None else node.top_up
    lo, hi = float(levels[0]), float(z.min()) - off + 60.0
    for _ in range(40):
        h = (lo + hi) / 2
        out = float(np.interp(h, levels, flows)) + _over(h + off, s, z)
        lo, hi = (h, hi) if out < q else (lo, h)
    return hi


def breaches(sc, sid: str, off: float, progression: str, brings, one: Optional[tuple[str, str]] = None) -> list[tuple[object, object]]:
    """Where the other dams that fail stand in the model, and their breaches in the flood `sid`. brings(river mile): the largest flow that comes there before the breach flood does. Where that alone reaches
    the level at which a dam fails, its breach waits for the breach flood: a reservoir that has run out by then would make the flood below it look smaller. one: river and reach of a 1D model."""
    out = []
    for k in sc.nodes if one else sc.links:
        f = k.way.dam
        if f is not None:
            f.starts[sid] = max(f.trigger, round(carries(k.way, brings(k.way.road.mile), off, k if one else None) + WAVE_FT, 2)) if f.waits else f.trigger
            at, ground = (k.up.mid, max(k.up.bed, k.down.bed)) if one else (k.at, max(k.low))
            out.append(((*one, k.rs) if one else k.name, breach(f, f.starts[sid], at, off, ground, progression)))
    return out


def early(ways: list, sid: str, main: str) -> list[str]:
    """What to say about the dams that the storm alone overtops."""
    return [f"The design storm alone brings the water at {w.road.name} to {w.dam.starts[sid] - WAVE_FT:,.1f} ft, {w.dam.starts[sid] - WAVE_FT - w.road.level:.1f} ft over its top, before {main} fails. In this model it holds until the "
            f"flood from {main} comes, and fails at {w.dam.starts[sid]:,.1f} ft: with its reservoir still full the flood below it is the largest. It could fail earlier."
            for w in ways if w.dam is not None and w.dam.waits and w.dam.starts.get(sid, -1e9) - WAVE_FT > w.road.level]
