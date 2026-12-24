"""The HEC-RAS variable list: every number OpenEAP puts in the RAS model, with a suggestion and the reason (settings.py)."""

from __future__ import annotations

import math
from functools import lru_cache
from importlib import resources
from typing import Optional

import numpy as np
import yaml

from . import ras_files, roads, timing
from .ras_files import MOST_BEFORE_DOUBLE, SA_TOL_FT
from .settings import Sheet

FT_PER_MI = 5280.0
SECONDS = [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 36, 40, 60]  # computation intervals HEC-RAS offers
STEPS = [s for s in SECONDS if s < 1 or s in ras_files.WRITES]  # the ones OpenEAP suggests: with the others HEC-RAS can write the flow at the dam only every minute or two
CELLS = [20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500]
MAX_CELLS = 25_000  # keeps one run to minutes on an ordinary computer
SIDE_VALLEYS = 1.4  # Lake Needwood: 5,280 acres of mesh where the corridor and its room are 3,508
LONG_RUN_S = 3600.0  # small cells need short steps too: past this the suggestion goes to larger cells, while the flood is this many cells wide
LEAST_ACROSS = 20
ACROSS = 6.0  # cells across the sunny-day flood in its own mesh. HEC's 2D manual: "5 to 7 (or more) cells across the channel"
OWN_MESH = 0.75  # it gets one where its cells are at most this much of the others
SUNNY_CELLS, SUNNY_RUN_S = MAX_CELLS, 900.0  # and its run stays this small and this short
SUNNY_SHARE = 0.45  # its width as part of the design flood's: median of 12 real dams, 0.03 to 0.77
SUNNY_LAID = 1.5  # its mesh lies on all ground up to 2 ft above the water of the first look: so much wider than the flood, without the room beside it
EQUATIONS = {1: "Full equations, SWE-ELM", 2: "Full equations, SWE-EM (stricter)", 0: "Diffusion wave (faster)"}
METHODS = {"froehlich_2008": "Froehlich 2008", "froehlich_1995": "Froehlich 1995", "von_thun_1990": "Von Thun and Gillette 1990"}
MODELS = {"2d": "2D: a mesh of cells over the whole valley", "1d": "1D: cross sections along the river (fast)"}
SOLVERS = {"fd": "Finite difference", "fv": "Finite volume"}
FRICTION = {1: "Average conveyance", 2: "Average friction slope, HEC-RAS's default"}  # its own numbers
WORDS = {"sdf": "Design flood breach", "sunny_day": "Sunny-day breach"}


@lru_cache(maxsize=1)
def manning_table() -> dict:
    return yaml.safe_load(resources.files("openeap.config").joinpath("manning.yaml").read_text(encoding="utf-8"))


def manning(classes: list[Optional[int]]) -> tuple[float, dict[str, float]]:
    """(average n, share of each land cover) over the sampled points."""
    t = manning_table()["classes"]
    known = [c for c in classes if c in t]
    if not known:
        raise ValueError("no land cover here")
    n = float(np.mean([(t[c]["low"] + t[c]["high"]) / 2 for c in known]))
    share = {t[c]["name"]: 100.0 * known.count(c) / len(known) for c in sorted(set(known), key=known.count, reverse=True)}
    return round(n, 3), share


def wave_speed(height_ft: float) -> float:
    """A quick measure of how fast the flood moves near the dam, ft/s: half the wave speed in water as deep as the dam is high."""
    return 0.5 * math.sqrt(32.2 * max(height_ft, 4.0))


def pick_step(cell_ft: float, speed: float, most: float = 1.0) -> float:
    return max([s for s in STEPS if s <= most * cell_ft / speed] or [STEPS[0]])


def finer_step(step: float, ratio: float) -> float:
    """The computation interval for cells `ratio` times the size of those that `step` is for."""
    return float(max([x for x in STEPS if x <= step * ratio * 1.001], default=STEPS[0]))


def sunny_room(cell: float, width: float) -> float:
    """How far the sunny-day flood's own mesh reaches beside it."""
    return max(4.0 * cell, 0.15 * width, 100.0)


def sunny_cells(cell: float, width: float, length: float, laid: float = 0.0) -> float:
    """How many cells its mesh has. laid: the width of the ground it lies on, where that is known."""
    return ((laid or SUNNY_LAID * width) + 2 * sunny_room(cell, width)) * length / cell**2


def sunny_cell(v: dict, width: float, length: float, hours: float, laid: float = 0.0) -> float:
    """The size of these cells: ACROSS over the width of the flood, as far as the number of cells and the time allow."""
    fits = [c for c in CELLS if c <= OWN_MESH * float(v["cell_ft"])]
    cells = lambda c: sunny_cells(c, width, length, laid)  # noqa: E731
    takes = lambda c: timing.compute_s("2d", "sunny_own", cells(c), hours, finer_step(float(v["step_s"]), c / float(v["cell_ft"])))  # noqa: E731
    want = max([c for c in fits if width / c >= ACROSS], default=fits[0] if fits else math.inf)
    return float(next((c for c in fits if c >= want and cells(c) <= SUNNY_CELLS and takes(c) <= SUNNY_RUN_S), v["cell_ft"]))


def sunny_mesh(v: dict, area_sqft: float) -> tuple[float, float]:
    """(size of the cells, how many) of the sunny-day flood's own mesh, before the first look has shown how wide that flood is. (0, 0): it has none. area_sqft: of the other mesh."""
    own, length = float(v.get("sunny_day_cell_ft") or 0.0), float(v["length_mi"]) * FT_PER_MI
    width = SUNNY_SHARE * max(area_sqft / SIDE_VALLEYS / length - 2 * float(v["margin_ft"]), 100.0)
    cell = own or sunny_cell(v, width, length, float(v["sunny_day_hours"]))
    return (cell, sunny_cells(cell, width, length)) if cell <= OWN_MESH * float(v["cell_ft"]) else (0.0, 0.0)


def datum(run) -> tuple[Optional[float], str]:
    """(NAVD88 minus the project's datum, where it comes from)."""
    p = run.project
    ev = run.evidence()
    if ev is not None:
        fs = ev.get("project.datum_offset_ft")
        if fs:
            return float(fs[-1].value), "Lidar on the dry dam crest against the crest elevation in the project."
        fs = ev.get("dam.crest_elev_navd88_ft")
        if fs:
            return round(float(fs[-1].value) - p.dam.crest, 2), "Lidar elevation of the dam crest minus the crest elevation in the project."
    return None, "Unknown: enter NAVD88 minus the project's elevations (0 when the project is already on NAVD88)."


def _roughness(s: Sheet, reach) -> None:
    from .ras_cover import bankfull_width_ft

    table = manning_table()
    s.group = "Roughness (Manning's n)"
    s.add("n_by", "Where Manning's n comes from", "cover", "The stream runs much faster than the woods and yards beside it. With one value the "
          "sunny-day flood, which stays near the stream, would come too late on the maps.", kind="choice",
          choices={"cover": "The stream channel and the land cover", "one": "One value for the whole valley"})
    s.add("channel_n", "Manning's n, stream channel", table["channel"]["normal"], table["channel"]["why"], low=0.01, high=0.3)
    a, b = (bankfull_width_ft(reach.area_at(m)) for m in (0.0, reach.length_mi))
    s.add("channel_ft", "Width of the stream channel", 0, f"0: from the drainage area, {a:.0f} ft at the dam to {b:.0f} ft at the end (nationwide "
          "curve of Bieger and others, 2015). It follows the lowest ground in the lidar.", units="ft", low=0, high=5000)
    classes = reach.cover_to(float(s.get("length_mi") or reach.length_mi))[0] or []
    known = [c for c in classes if c in table["classes"]]
    for c in sorted(set(known), key=known.count, reverse=True):
        t = table["classes"][c]
        s.add(f"n_{c}", f"Manning's n, {t['name'].lower()}", round((t["low"] + t["high"]) / 2, 3),
              f"{100 * known.count(c) / len(known):.0f}% of the valley. {t['low']:g} to {t['high']:g} in the HEC-RAS 2D manual; this is the middle.", low=0.01, high=0.5)
    n, why = reach.roughness(float(s.get("length_mi") or reach.length_mi))
    s.add("manning_n", "Manning's n, one value", n, why + " Used in the first look, where the land cover is unknown, and everywhere if you choose one value.",
          low=0.01, high=0.5)
    s.add("near_dam_n", "Manning's n right below the dam, times", 2.0, "HEC's dam break guidance: about double, for the turbulence, sediment and debris of the breach. At two real dams the water stood 3 to 5 ft higher with it "
          "in the first 1,000 ft, and further down the flood came 2 to 7 minutes later and 2 to 5% smaller. 1 leaves it out, and so does a 2D model with one value for the whole valley.", low=0.5, high=4)
    s.add("near_dam_ft", "Back to the normal n over", 2640.0, "OpenEAP's choice, half a mile: HEC gives no distance.", units="ft", low=0, high=50000)


TOO_STEEP_1D = 0.1  # HEC-RAS Hydraulic Reference Manual, basic assumptions: 1D is made for slopes of less than 1 in 10


def suggest_method(run, reach) -> tuple[str, str]:
    """(1d or 2d, why): 2D, unless the valley is too long and narrow for a mesh of this many cells to show it."""
    deep = np.array([x["depth_ft"] for x in reach.sections], float)
    width = reach.corridor_area_sqft / max(reach.length_mi * FT_PER_MI, 1)
    ratio = width / max(float(np.median(deep)), 1.0)
    cells = width / math.sqrt(reach.corridor_area_sqft / MAX_CELLS)
    said = f"The flood here is about {width:,.0f} ft wide and {np.median(deep):.0f} ft deep over {reach.length_mi:.1f} miles."
    if reach.flood.get("hill"):
        return "2d", (f"{said} At river mile {reach.flood['hill']['river_mile']:g} the stream on the map runs into a hill, so the valley is closed there. A 1D model needs a lower end where its water runs out; 2D shows how "
                      "the flood stands in the valley and where it finds a way out of it.")
    at, bed = (np.array([x.get(k) if x.get(k) is not None else np.nan for x in reach.sections], float) for k in ("station_ft", "ground_ft"))
    fall = -np.diff(bed) / np.maximum(np.diff(at), 1.0)
    if (fall > TOO_STEEP_1D).any():
        i = int(np.nanargmax(fall))
        return "2d", (f"{said} Between river mile {at[i] / FT_PER_MI:.1f} and {at[i + 1] / FT_PER_MI:.1f} the stream falls {bed[i] - bed[i + 1]:,.0f} ft, {100 * fall[i]:.0f} ft in every 100. HEC gives 1 in 10 as the limit "
                      "for 1D, which swings or breaks down there. 2D handles a stream like that.")
    if cells < 8 and ratio < 40:
        return "1d", (f"{said} It is long and stays between two valley sides, which 1D shows well, and a mesh of a size this computer runs in an hour would be only "
                      f"{cells:.0f} cells wide.")
    return "2d", (f"{said} 2D follows the water wherever the ground lets it go: over flat ground, up side valleys and round buildings on a rise. That makes the better flood map "
                  "for an EAP. 1D is the fast choice, minutes against most of an hour; it is good where the valley is narrow, and for a first look.")


def ras(run) -> Sheet:
    """Needs the hydrology and breach stages to have run, and research to have found the river and the corridor."""
    from .ras_scene import Reach

    s = Sheet(run, "ras")
    reach = Reach.of(run)  # raises HecError when research has not run
    s.group = "1D or 2D"
    how, why = suggest_method(run, reach)
    one = s.add("method", "Do you want a 1D or a 2D model?", how, why, kind="choice", ask=True, choices=MODELS) == "1d"
    area_sqft = _terrain(s, run, reach)
    if one:
        miles = _sections(s, run, reach)
    else:
        miles, cell = _mesh(s, run, reach, area_sqft)
    _dam(s, run)
    _breach(s, run, one)
    _flows(s, run, reach, one)
    roads.add(s, run, reach, one)
    if one:
        _compute_1d(s, run)
    else:
        _compute_2d(s, run, cell)
    _runs(s, run, reach, miles, one)
    return s


def _terrain(s: Sheet, run, reach) -> float:
    s.group = "Ground and projection"
    epsg, name = reach.default_epsg
    s.add("epsg", "Map projection (EPSG code)", epsg, f"{name}: the usual one here, in feet.", low=1024, high=999999, advanced=True, plain=True)
    off, why = datum(run)
    s.input("datum_offset_ft", "NAVD88 minus project elevations", why + " HEC-RAS uses NAVD88, like the lidar.", units="ft",
            low=-3000, high=30000, computed=off)
    s.add("terrain_file", "Your own terrain file", "none", "USGS 3DEP lidar is downloaded for the valley. To use your own survey, give the "
          "path of a GeoTIFF in feet, NAVD88.", kind="text")
    area_sqft = reach.corridor_area_sqft
    step = next((x for x in (3, 5, 8, 10, 15, 20, 30) if reach.box_sqft / x**2 <= 60e6), 30)
    s.add("terrain_ft", "Terrain grid", step, "Fine enough to hold the channel and the road banks; 3 ft is the full detail of 1 m lidar.",
          units="ft", low=1, high=100)
    return area_sqft


def _length(s: Sheet, reach) -> float:
    big = reach.large_river
    if big is None:
        miles = s.add("length_mi", "Length of river modeled", reach.length_mi, "The reach searched below the dam. Go on until the breach adds "
                      "less than 1 to 2 ft to the flood (FEMA P-946).", units="miles", low=0.25, high=100)
        s.var("length_mi").why += "".join(f" {x}" for x in reach.road_beyond(float(miles)))
        return miles
    return s.add("length_mi", "Length of river modeled", big.end_mi, f"To {big.name}, which the stream runs into {big.mile:g} miles below the dam. About {big.breach_cfs:,.0f} cfs of the breach "
                 f"flood get there on paper. That river carries {big.mean_cfs:,.0f} cfs on average and several times as much in most years, so it has room for the flood, and FEMA P-946 ends the "
                 f"study at such a river. The research looked {reach.length_mi:g} miles down: a larger number here goes on along the river.", units="miles", low=0.25, high=100)


def _toe(s: Sheet, d, to: str) -> None:
    s.add("toe_ft", f"From the dam's centerline to the {to}", float(round((d.crest_width_ft or 20) / 2 + 2.5 * d.height_ft, -1)),
          "The foot of the dam: half the crest and a 2.5 to 1 slope.", units="ft", low=0, high=5000)


def mesh_sqft(reach, margin: float, miles: float) -> float:
    """What the mesh will cover, before the first look has shown it: the screening corridor with the room beside it, and the side valleys."""
    return SIDE_VALLEYS * (reach.corridor_area_sqft + 2 * margin * reach.length_mi * FT_PER_MI) * miles / max(reach.length_mi, 0.01)


def _mesh(s: Sheet, run, reach, area_sqft: float) -> tuple[float, float]:
    d = run.project.dam
    s.group = "2D flow area (mesh)"
    miles = _length(s, reach)
    width = area_sqft / max(reach.length_mi * FT_PER_MI, 1)
    margin = s.add("margin_ft", "Room beside the flood", float(max(300, round(0.15 * width, -2))), "The mesh reaches this far past the "
                   "flood on each side. A first look with large cells finds how far the flood really spreads, and the mesh covers that plus this room.", units="ft",
                   low=0, high=20000)
    full = mesh_sqft(reach, margin, miles)
    fits = [c for c in CELLS if full / c**2 <= MAX_CELLS and c >= width / 40] or CELLS[-1:]
    speed, begin = wave_speed(d.height_ft), reach.flood_start_hr()
    hours = {k: reach.hours(k, miles, begin if k != "sunny_day" else 0.0) for k in ("sunny_day", "sdf_no_breach", "sdf")}

    def takes(c: float) -> float:
        return sum(timing.compute_s("2d", k, full / c**2, h, pick_step(c, speed)) for k, h in hours.items())

    pick = next((c for c in fits if takes(c) <= LONG_RUN_S or width / c < LEAST_ACROSS), fits[-1])
    cell = s.add("cell_ft", "Cell size", float(pick), "", units="ft", low=5, high=2000)
    v = s.var("cell_ft")
    v.why = (f"About {full / cell**2:,.0f} cells. The flood is about {width:,.0f} ft wide, so that is {width / cell:.0f} cells across; the "
             "ground inside each cell still counts, because HEC-RAS keeps its full shape. Smaller cells show more and run longer"
             + (f": with {fits[0]:g} ft the runs would take {takes(fits[0]) / max(takes(pick), 1.0):.0f} times as long." if pick != fits[0] else "."))
    if run.record.get("breach.sunny_day.selected_method") is not None:
        s.add("sunny_day_cell_ft", "Cells for the sunny-day flood", 0, "0: OpenEAP decides. This flood is much narrower than the design flood, and where it is only two or three cells wide its "
              "water comes out 1 to 2 ft too low. So it gets a mesh of its own along the river, with cells of a sixth of the width it has in a first look, or as small as a run of a quarter of an "
              "hour allows. Enter the cell size from above to have one mesh for all runs.", units="ft", low=0, high=2000)
    _toe(s, d, "mesh")
    _roughness(s, reach)
    s.group = "2D flow area (mesh)"
    for key, label, val, hi in (("volume_tol", "Cell volume filter", 0.01, 1.0), ("area_fraction", "Smallest cell area fraction", 0.01, 1.0),
                                ("profile_tol", "Face profile filter", 0.01, 1.0), ("face_area_tol", "Face area filter", 0.01, 1.0),
                                ("conveyance_ratio", "Face conveyance ratio", 0.02, 1.0), ("laminar_depth", "Face laminar depth", 0.2, 5.0)):
        s.add(key, label, val, "HEC-RAS default.", low=0.0001, high=hi, advanced=True, units="ft" if key != "area_fraction" and key != "conveyance_ratio" else "")
    return miles, cell


def _dam(s: Sheet, run) -> None:
    d = run.project.dam
    s.group = "Dam and reservoir"
    s.input("dam.crest_coefficient", "Top of dam weir coefficient", "Same number as in HEC-HMS.", low=1.5, high=4.0)
    s.add("dam_width_ft", "Width of the crest", float(d.crest_width_ft or 20.0), "From the project." if d.crest_width_ft else
          "Not known; 20 ft is typical and has little effect.", units="ft", low=1, high=500)
    s.add("spillway", "Spillway", "in the dam's profile", "Each outlet is a low stretch in the dam's profile, as long as gives the same rating as in "
          "HEC-HMS. Change it on the HEC-HMS list.", kind="note")
    s.add("storage_curve", "Storage curve", "same as HEC-HMS", "Raised to NAVD88.", kind="note")


def _breach(s: Sheet, run, one: bool) -> None:
    d, rec = run.project.dam, run.record
    s.group = "Breach"
    s.input("breach.selected_method", "Breach formula", "Froehlich 2008 fits the most recent set of failed dams. The others are in the breach "
            "gate for comparison.", kind="choice", choices=METHODS, computed="froehlich_2008")
    for sid in ("sdf", "sunny_day"):
        if rec.get(f"breach.{sid}.selected_method") is None:
            continue
        w, m = WORDS[sid], METHODS.get(str(rec.get(f"breach.{sid}.selected_method")), "")
        got = rec.get(f"breach.{sid}.suggested") or {}
        s.add(f"{sid}_bottom_width_ft", f"{w}: bottom width", got.get("bottom_width_ft", rec.get(f"breach.{sid}.selected_bottom_width_ft")),
              f"{m}: {got.get('fitted') or 'average width less the side slopes.'}", units="ft", low=0, high=d.crest_length_ft)
        s.add(f"{sid}_side_slope", f"{w}: side slopes", got.get("z", rec.get(f"breach.{sid}.selected_z")), f"{m}, horizontal to 1 vertical.", low=0, high=5)
        s.add(f"{sid}_formation_hr", f"{w}: time to form", got.get("tf_hr", rec.get(f"breach.{sid}.selected_tf_hr")), f"{m}. Shorter gives a higher peak.",
              units="hr", low=0.02, high=48)
        mode = rec.get(f"breach.{sid}.suggested_mode") or rec.get(f"breach.{sid}.mode")
        s.add(f"{sid}_mode", f"{w}: how it fails", mode, "The design flood goes over the dam." if mode == "overtopping" else
              ("Fair weather, so water erodes a pipe through the dam." if sid == "sunny_day" else "The design flood stays below the crest, so it fails by piping."),
              kind="choice", choices={"overtopping": "Overtopping", "piping": "Piping"})
        s.add(f"{sid}_weir_coef", f"{w}: breach weir coefficient", 2.6, "HEC-RAS default for an earth breach.", low=1.5, high=3.5)
        s.add(f"{sid}_trigger_ft", f"{w}: starts when the pool reaches", round(float(rec.get(f"breach.{sid}.failure_pool_elev_ft")) - 0.1, 2),
              "Just under the highest pool HEC-HMS gives, so that it starts at the peak." if sid == "sdf" else "Just under normal pool, so that it starts with the run.",
              units="ft, project datum")
    s.input("breach.bottom_elev_ft", "Bottom of the breach", "The streambed at the dam. The size and the time of the breach follow from its height, from here to the top of the dam. "
            "HEC-RAS cannot breach below the ground next to the dam, so where the lidar shows water or higher ground there, the model cuts it down to this level.", computed=d.streambed_elev_ft,
            units="ft, project datum", high=d.crest)
    s.add("breach_floor", "Clear the ground where the breach pours out", True, "The foot of the dam can still lie in the first cross sections. The breach goes on through it, down to its own "
          "bottom: otherwise the flood stands behind that sill and the run can go unstable." if one else "Cuts the first cells below the dam down to the bottom of the breach, as wide as the "
          "breach at its top. Cells left on the hillside there hold water above the pool, and the flow through the breach then jumps back and forth.", kind="yesno")
    s.add("piping_coef", "Piping flow coefficient", 0.5, "HEC-RAS default is 0.5 to 0.6 for a rough hole.", low=0.2, high=1.0, advanced=True)
    s.add("progression", "How the breach grows", "linear", "A steady growth, the HEC-RAS default.", kind="choice",
          choices={"linear": "Linear", "sine": "Sine wave (slow, fast, slow)"})


def _flows(s: Sheet, run, reach, one: bool) -> None:

    s.group = "Flows in and out"
    s.add("dam_inflow", "Flow into the reservoir", "from HEC-HMS", "The design flood HEC-HMS computed, hour by hour.", kind="note")
    sides = len(reach.joining(float(s.get("length_mi") or reach.length_mi)))
    s.add("side_inflows", "Side streams", "from HEC-HMS", f"{sides} side stream{'s enter where each one meets' if sides != 1 else ' enters where it meets'} the valley. The sunny-day "
          "breach uses their average flow." if sides else "None found below the dam that bring water of their own.", kind="note")
    s.add("sunny_inflow_cfs", "Sunny-day flow into the reservoir", reach.mean_flow, "Average flow of the river (NHDPlus)." if reach.mean_flow else
          "Not known; too small to matter beside the breach.", units="cfs", low=0, high=1e6)
    s.add("outlet_slope", "Slope at the downstream end", reach.slope_at(s.get("length_mi")), "The river's slope there, for normal depth. It matters only near the end of the "
          "model.", low=0.00001, high=0.2)
    if one:
        peaks = [run.record.get(f"breach.{k}.peak_outflow_cfs") for k in ("sunny_day", "sdf")]
        small = min([float(q) for q in peaks if q] or [0.0])
        s.add("pilot_cfs", "Least flow in the river", float(f"{max(0.01 * small, reach.mean_flow, 5.0):.2g}"), "A 1D model gets unstable where the river runs nearly dry. "
              "HEC's rule of thumb is 1% of the peak flow, and never over 10%. The dam always lets this through, and the reservoir gets it on top of its inflow.", units="cfs",
              low=0.1, high=1e5)
    else:
        s.add("inflow_slope", "Slope where side streams enter", 0.01, "Spreads each inflow along its line; little effect.", low=0.0001, high=0.5,
              advanced=True)

    if one:
        s.add("banks", "Road and railroad banks across the valley", "open", "A bank holds the flood back. Leave them out only when the 1D model does not get stable with them; the water above each road then "
              "comes out too low, and the flood below too high and too early.", kind="choice", choices={"open": "In the model", "none": "Left out"}, advanced=True)
        s.add("bank_contraction", "Loss where the water narrows into an opening", 0.3, "HEC-RAS manual: 0.3 for a bridge, times the change in velocity head.", low=0, high=1, advanced=True)
        s.add("bank_expansion", "Loss where it widens below an opening", 0.5, "HEC-RAS manual: 0.5 for a bridge. Without these two the water above a bank comes out too low.",
              low=0, high=1, advanced=True)
    else:
        s.add("bank_faces", "Cell faces along road and railroad banks", True, "Lines the cells up along the top of each bank that stands 3 ft or more above the valley floor, as breaklines do. "
              "Without it part of the flood runs through the banks, and no culvert or bridge can be entered.", kind="yesno", advanced=True)


def double_after(s: Sheet, run) -> int:
    """HEC-RAS 6.2 and 6.6 alike hold a breach still for one step at every doubling of the interval and never make up for it: with 5 steps in between,
    HEC-RAS's own number, a breach fell 18% behind. So it doubles after the breach has formed; where that takes long, one step in 100 is less than 2%."""
    forms = max((float(s.get(f"{k}_formation_hr")) for k in ("sdf", "sunny_day") if run.record.get(f"breach.{k}.selected_method") is not None), default=0.0)
    return int(min(MOST_BEFORE_DOUBLE, max(60, np.ceil(1.2 * forms * 3600 / float(s.get("step_s"))))))


def _compute_2d(s: Sheet, run, cell: float) -> None:
    d = run.project.dam
    s.group = "Computation"
    eq = s.add("equation", "Equations", 1, "A dam-break wave changes fast, so HEC-RAS guidance is the full equations. Diffusion wave is a quick first "
               "look.", kind="choice", choices=EQUATIONS)
    speed = wave_speed(d.height_ft)
    s.add("step_s", "Computation interval", pick_step(cell, speed, 1.0 if eq else 2.0), f"The water crosses about one cell per step at {speed:.0f} ft/s near the "
          "dam (Courant number near 1). Shorten it if the run is unstable.", units="s", kind="choice", choices={x: f"{x:g}" for x in SECONDS})
    s.add("adjust_step", "Let HEC-RAS adjust the interval", True, "It shortens the interval while the water is fast and lengthens it after, so the run is "
          "both safer and quicker.", kind="yesno")
    if s.get("adjust_step"):
        s.add("courant_max", "Courant number that halves the interval", 1.0 if eq else 3.0, "HEC-RAS guidance for these equations.", low=0.1, high=10, advanced=True)
        s.add("courant_min", "Courant number that doubles the interval", 0.1, "Lower than HEC-RAS's own. It works out the flow through the dam from the levels of the step before, and while a breach "
              "stands deep in water, that flow jumps up and down from one long step to the next.", low=0.01, high=5, advanced=True)
        s.add("double_after", "Steps below that number before the interval doubles", double_after(s, run), "HEC-RAS stops a breach for one step whenever the interval doubles. With "
              "few steps in between, the breach falls behind its plan and then opens all at once. HEC-RAS takes any number over 100 as 1, without a word.", units="steps", low=1,
              high=MOST_BEFORE_DOUBLE, advanced=True)
    s.add("theta", "Theta (implicit weighting)", 1.0, "HEC-RAS default, the most stable.", low=0.6, high=1.0, advanced=True)
    s.add("ws_tol_ft", "Water surface tolerance", 0.01, "HEC-RAS default.", units="ft", low=0.0001, high=0.5, advanced=True)
    s.add("volume_tol_ft", "Volume tolerance", 0.01, "HEC-RAS default.", units="ft", low=0.0001, high=0.5, advanced=True)
    s.add("sa_tol_ft", "Tolerance of the reservoir's level", SA_TOL_FT, "HEC-RAS's own is 0.05 ft. A small reservoir falls less than that in one step, and HEC-RAS then goes on without having balanced the "
          "step: the valley gets up to 3% more water than the reservoir loses. The finer one costs no time.", units="ft", low=0.00001, high=0.5, advanced=True)
    s.add("max_iterations", "Most iterations per step", 20, "HEC-RAS default.", low=1, high=40, advanced=True)
    s.add("link_iterations", "Most iterations between reservoir and valley", 0, "HEC-RAS default. Try 5 if the flow through the breach jumps; the run then takes two to four times as long.",
          low=0, high=20, advanced=True)
    s.add("link_flow_tol_pct", "Flow tolerance of those iterations", 2.0, "Used only with the iterations above. A tight tolerance repeats nearly every step.", units="%",
          low=0.01, high=10, advanced=True)
    s.add("submergence_exponent", "Weir flow submergence exponent", 3.0, "1 to 3. With 1, the HEC-RAS default, the flow through the breach swings back and forth once the water stands at "
          "about the same level on both sides. HEC's 2D manual advises 3 against that. The peak stays the same.", low=1, high=3, advanced=True)
    s.add("eddy", "Turbulence (eddy viscosity coefficient)", 0.0, "0 leaves turbulence out, the HEC-RAS default; it matters little for the depth.",
          low=0, high=10, advanced=True)
    s.add("cores", "Processor cores", 0, "0 uses all of them.", low=0, high=64, advanced=True)


def _hydrograph_s(run, forms: list[float], step: float) -> int:
    """At least 30 values while the breach forms (minutes), and while the reservoir would run out at the peak flow, as far as the computation step allows it."""
    fast = [60 * m for m in forms]
    for k in ("sdf", "sunny_day"):
        acft, cfs = (float(run.record.get(f"breach.{k}.{x}") or 0.0) for x in ("vw_acft", "peak_outflow_cfs"))
        if acft > 0 and cfs > 0:
            fast.append(acft * 43560.0 / cfs)
    return ras_files.written_s(step, min(min(fast, default=1800.0) / 30, 60.0))


def _runs(s: Sheet, run, reach, miles: float, one: bool) -> None:
    s.group = "Runs and output"
    forms = [float(x.value) * 60 for x in s.vars if x.key in ("sdf_formation_hr", "sunny_day_formation_hr") and x.value is not None]
    fast = min(forms, default=60.0)
    every = 1 if one else next((m for m in (5, 2) if 4 * m <= fast), 1)
    s.add("mapping_min", "Map output every", every, "Arrival times go on the maps to 5 minutes." if one or every == 5 else f"The faster breach forms in {fast:.0f} minutes. Longer steps "
          "between the outputs would miss its peak.", units="min", kind="choice", choices={x: str(x) for x in (1, 2, 5, 10, 15, 30)})
    step = float(s.get("step_s"))
    often = _hydrograph_s(run, forms, step)
    s.add("hydrograph_s", "Flow at the dam every", often, "The flood leaves the dam within minutes, and longer steps between the values would cut off its peak." if often < 60 else
          "Fine enough for the peak at the dam." if step in STEPS else f"HEC-RAS writes it only after a whole number of computation steps, and {step:g} s fit into no shorter time that it has. "
          f"With a computation interval of {max(x for x in STEPS if x < step):g} s the peak at the dam would show better.", units="s", kind="choice",
          choices={x: f"{x:g}" for x in ras_files.WRITES if x <= 600}, advanced=True)
    begin = s.add("sdf_start_hr", "Design flood runs: start", reach.flood_start_hr(), "Hours into the HEC-HMS storm. Before this the dam and the side "
                  "streams pass almost nothing, so starting later saves computing time. The pool starts where HEC-HMS has it then.", units="hr", low=0,
                  high=1000)
    s.add("sdf_hours", "Design flood runs: length", reach.hours("sdf", miles, begin), "Until the pool peaks, the breach forms and the flood passes "
          "the end of the model, plus 2 hours. Longer where the side streams' own floods reach that end later. If the water at the lower end is still near its highest then, a 1D model is run again for longer, "
          "unless you set the length yourself.", units="hr", low=0.5, high=500)
    s.add("sunny_day_hours", "Sunny-day run: length", reach.hours("sunny_day", miles), "An estimate of when the breach flood has passed the end of the "
          "model. If the water is still rising then, OpenEAP runs it again for longer, unless you set the length yourself.", units="hr", low=0.5, high=500)


def _sections(s: Sheet, run, reach) -> float:
    from .ras1d import spacing

    d = run.project.dam
    s.group = "Cross sections"
    miles = _length(s, reach)
    depth = float(np.median([x["depth_ft"] for x in reach.sections]))
    x, y = reach.sections[0], reach.sections[-1]
    slope = max((x["ground_ft"] - y["ground_ft"]) / max(y["station_ft"] - x["station_ft"], 1.0), 1e-4) if "ground_ft" in x else reach.end_slope
    gap = spacing(depth, slope)
    s.add("xs_spacing_ft", "Distance between cross sections", gap, f"Samuels' rule, 0.15 of the depth over the slope of the bed ({0.15 * depth / slope:,.0f} ft here), but no more than "
          "500 ft, because the front of a breach flood is steep. Closer at the dam, beside road banks and where the streambed falls steeply.", units="ft", low=50, high=5000)
    s.add("xs_closest_ft", "The least distance between cross sections where the bed falls steeply", 100.0, "Samuels' rule with the slope and the depth of each place would put them even closer "
          "at a sudden drop, but sections closer than this cross each other in the bends.", units="ft", low=25, high=5000, advanced=True)
    width = reach.corridor_area_sqft / max(reach.length_mi * FT_PER_MI, 1)
    s.add("margin_ft", "Room beside the flood", float(max(500, round(0.25 * width, -2))), "How far past the screening flood a cross section may go to find high ground.",
          units="ft", low=0, high=20000)
    s.add("xs_rise", "Height of the ends above the flood", 0.3, "The sections go up both valley sides to this much of the flood's depth above it (at least 5 ft). If the water "
          "still reaches an end, OpenEAP makes them longer and runs again.", units="of the depth", low=0.05, high=5)
    _toe(s, d, "first cross section")
    s.add("htab_ft", "Step of the sections' property tables", 0.5, "HEC-RAS looks up area and conveyance by level; it keeps 100 levels per section, so a tall one gets a larger step.",
          units="ft", low=0.05, high=5, advanced=True)
    _roughness(s, reach)
    return miles


def _compute_1d(s: Sheet, run) -> None:
    d = run.project.dam
    s.group = "Computation"
    solver = s.add("solver", "Solution method", "fv", "Finite volume (new in HEC-RAS 6.0) copes with a sudden flood in a nearly dry river. Finite difference, the older 1D method, is quicker "
                   "but goes unstable there more often. If the one chosen here does not finish, OpenEAP tries a shorter interval and then the other one, and says so.", kind="choice", choices=SOLVERS)
    speed = wave_speed(d.height_ft)
    gap = min(100.0, s.get("xs_spacing_ft")) if solver == "fv" else 0.5 * s.get("xs_spacing_ft")
    s.add("step_s", "Computation interval", pick_step(gap, speed), ("The flood crosses no more than the shortest distance between two sections, at the dam, per step" if solver == "fv" else
                                                                    "The flood crosses half the distance between two sections per step") + f" at {speed:.0f} ft/s. Shorten it if the run is unstable.", units="s", kind="choice", choices={x: f"{x:g}" for x in SECONDS})
    s.add("warmup_hr", "Time for the river to settle before each run", 3.0, "HEC-RAS first runs this long at the flows of the start, with what the dam lets go coming into the reservoir, so that "
          "its own first guess of the water levels does not run down the valley as a flood of its own.", units="hr", low=0, high=48)
    if solver == "fd":
        s.add("mixed", "Mixed flow", True, "Lets the river run fast (supercritical) in steep places and below the breach. HEC recommends it for a dam break.", kind="yesno")
        if s.get("mixed"):
            s.add("froude_limit", "Froude number where the damping is complete", 1.0, "HEC-RAS default for a dam break. Lower is more stable, higher more accurate.", low=0.1, high=2.0,
                  advanced=True)
            s.add("froude_power", "Damping exponent", 4, "HEC-RAS default. Lower is more stable, higher more accurate.", low=1, high=32, advanced=True)
    s.add("structure_factor", "Stability factor of the flow over the dam", 3.0, "1 to 3. With 1, the HEC-RAS default, HEC-RAS let 135 cfs over a spillway in New Hampshire for hours where its own weir "
          "formula says 555, the pool hung at the top of the dam and the peak came out 5% too small. HEC names this factor as the remedy. Dam breaks in Kansas and Pennsylvania stayed the same within 0.03%.",
          low=1, high=3, advanced=True)
    s.add("friction", "Friction between two cross sections", 1, "How HEC-RAS averages it. The solver settles at about the same levels either way, but HEC-RAS's first guess of the water in the river "
          "does not: above an open road across a plain in Illinois it began 2 ft too high with the average friction slope.", kind="choice", choices=FRICTION, advanced=True)
    s.add("theta", "Theta (implicit weighting)", 1.0, "HEC-RAS default, the most stable. 0.6 is the most accurate.", low=0.6, high=1.0, advanced=True)
    s.add("ws_tol_ft", "Water surface tolerance", 0.02, "HEC-RAS default.", units="ft", low=0.0001, high=0.5, advanced=True)
    s.add("max_iterations", "Most iterations per step", 20, "HEC-RAS default.", low=1, high=40, advanced=True)
    s.add("submergence_exponent", "Weir flow submergence exponent", 3.0, "1 to 3. With 1, the HEC-RAS default, the flow through a breach that stands deep in water drops out for a "
          "step now and then; 3 stops that and changes the peak by about 2%.", low=1, high=3, advanced=True)
    s.add("cores", "Processor cores", 0, "0 lets HEC-RAS choose.", low=0, high=64, advanced=True)
