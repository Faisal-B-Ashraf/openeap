"""The HEC-RAS variable list: every number OpenEAP puts in the RAS model, with a suggestion and the reason (settings.py)."""

from __future__ import annotations

import math
from functools import lru_cache
from importlib import resources
from typing import Optional

import numpy as np
import yaml

from .. import sunny_day, volumes
from ..breach import AGENCY, NAMES, RIGID
from ..research import gaps
from . import dams_above, own_ground, programs, ras_files, roads, timing
from .ras_files import MOST_BEFORE_DOUBLE, SA_TOL_FT
from .settings import Sheet

FT_PER_MI = 5280.0
SECONDS = [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 36, 40, 60]  # computation intervals HEC-RAS offers
STEPS = [s for s in SECONDS if s < 1 or s in ras_files.WRITES]  # the ones OpenEAP suggests: with the others HEC-RAS can write the flow at the dam only every minute or two
CELLS = [20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500]
MAX_CELLS = 25_000  # keeps one run to minutes on an ordinary computer
SIDE_VALLEYS = 1.4  # Lake Needwood: 5,280 acres of mesh where the corridor and its room are 3,508
LONG_RUN_S = 3600.0  # small cells need short steps too: past this the suggestion goes to larger cells
MOST_CORES = 8  # HEC's 2D manual, Table 5-3: the fastest number for meshes of 7,460 and 23,087 cells
LEAST_CFS = 5.0  # in the river of a 1D model with the finite volume solver, which HEC calls very stable for low flow
LEAST_ACROSS = 10  # but not to fewer than this many across the flood's mean width. The narrowest tenth of a valley (45% of the mean at the middle one of 102 dams) has 4 or 5 then, and floods on 4 to 7 cells agreed within 0.05 ft
BREACH_CELLS = 1.6  # how far the cells that a breach pours into reach beyond it, in widths of the breach: the flow then agrees best with the full flow equations through the breach (docs/training_record.md, 161)
OUTPUTS = 8  # times the 2D maps are written while the breach forms or the reservoir runs out: with 4 the peak flows in the first half mile came out 5 to 15% too low below small reservoirs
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
    from ..research.reservoir import tie

    p = run.project
    ev = run.evidence()
    if ev is not None:
        got = tie(ev, p.dam)
        if got:
            return got[0], f"Lidar: {got[1]}." if got[1] else "Lidar on the dry dam crest against the crest elevation in the project."
        fs = ev.get("dam.crest_elev_navd88_ft")
        if fs:
            return round(float(fs[-1].value) - p.dam.crest, 2), "Lidar elevation of the dam crest minus the crest elevation in the project."
    return None, "Unknown: enter NAVD88 minus the project's elevations (0 when the project is already on NAVD88)."


def _roughness(s: Sheet, reach, flat: bool = False) -> None:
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
    if flat:
        s.add("creek_times", "The stream in the 2D roughness, times its width", 2.5, "HEC-RAS gives each side of a cell one Manning's n and one hydraulic radius. Where the stream is narrower than a cell, the woods or "
              "fields beside it then slow the stream too, and a small flood comes out too low and too late further down. Drawn this much wider in the land cover, at most one cell wide, such a side carries about what the stream and "
              "the plain carry each by itself with 4 ft of water on the plain. 1: as wide as it is.", low=1, high=6)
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
    from . import their_model

    if their_model.mark(reach.run):
        s.var("n_by").why += " Where the river comes from FEMA's or your own HEC-RAS model, that model's roughness counts and not the values here."
        s.var("near_dam_n").why += " It counts for the roughness of FEMA's or your own HEC-RAS model as well." if flat or their_model.fits(reach.run) else " The HEC-RAS model of the river in this project stays as it is, without it."


TOO_STEEP_1D = 0.1  # HEC-RAS Hydraulic Reference Manual, basic assumptions: 1D is made for slopes of less than 1 in 10


def suggest_method(reach, miles: float) -> tuple[str, str]:
    """(1d or 2d, why) for a model of this length: 2D, unless the valley is too long and narrow for a mesh of this many cells to show it."""
    own = reach.upto(miles)
    deep = np.array([x["depth_ft"] for x in own], float)
    width = reach.width_to(miles)
    ratio = width / max(float(np.median(deep)), 1.0)
    cells = width / math.sqrt(reach.area_to(miles) / MAX_CELLS)
    said = f"The flood here is about {width:,.0f} ft wide and {np.median(deep):.0f} ft deep over {miles:.1f} miles."
    if reach.closed_by_hill(miles):
        return "2d", (f"{said} At river mile {reach.flood['hill']['river_mile']:g} the stream on the map runs into a hill, so the valley is closed there. A 1D model needs a lower end where its water runs out; 2D shows how "
                      "the flood stands in the valley and where it finds a way out of it.")
    if land := reach.over_land(miles):
        return "2d", (f"{said} The stream on the map ends {land[0][0]:.1f} miles below the dam, and from there the flood runs {sum(b - a for a, b in land):.1f} miles over land, without a bed that keeps it together. A 1D model takes "
                      "one level for the whole width of a cross section, which is wrong there. 2D lets the water spread along streets and slopes as it does.")
    at, bed = (np.array([x.get(k) if x.get(k) is not None else np.nan for x in own], float) for k in ("station_ft", "ground_ft"))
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
    from . import fema_model
    from .ras_scene import Reach

    s = Sheet(run, "ras")
    reach = Reach.of(run)  # raises HecError when research has not run
    miles = _length(Sheet(run, "ras"), reach)  # it stands further down the list, but the size of the flood depends on it
    s.group = "1D or 2D"
    how, why = suggest_method(reach, miles)
    one = s.add("method", "Do you want a 1D or a 2D model?", how, why + fema_model.which_way(run), kind="choice", ask=True, choices=MODELS) == "1d"
    _terrain(s, run, reach, miles)
    if one:
        _sections(s, run, reach)
    else:
        cell = _mesh(s, run, reach)
    _dam(s, run)
    _breach(s, run, one)
    _flows(s, run, reach, one)
    dams_above.add(s, run)
    roads.add(s, run, reach, one)
    if one:
        _compute_1d(s, run)
    else:
        _compute_2d(s, run, cell)
    _runs(s, run, reach, miles, one)
    return s


def _terrain(s: Sheet, run, reach, miles: float) -> None:
    s.group = "Ground and projection"
    epsg, name = reach.default_epsg
    s.add("epsg", "Map projection (EPSG code)", epsg, f"{name}: the usual one here, in feet.", low=1024, high=999999, advanced=True, plain=True)
    off, why = datum(run)
    s.input("datum_offset_ft", "NAVD88 minus project elevations", why + " HEC-RAS uses NAVD88, like the lidar.", units="ft",
            low=-3000, high=30000, computed=off)
    s.add("terrain_file", "Your own terrain file", "none", "USGS 3DEP lidar is downloaded for the valley. To use your own survey, give the "
          "path of a GeoTIFF in feet, NAVD88. Where it ends before the model does, the lidar goes on.", kind="text", check=lambda t: own_ground.usable(run, t))
    from . import fema_model, hidden_bed, survey, their_model

    own_ground.ask(s, run, reach, int(s.get("epsg")), miles)
    s.add("river_model", "A HEC-RAS model of this river that exists already, FEMA's or yours", their_model.usual(run), "At 79 of 91 dams a 1D model on FEMA's own cross sections and bridges gave FEMA's published flood levels. Models from lidar "
          f"alone gave them at none of 74. {fema_model.on_the_list(run)}", kind="choice", ask=fema_model.beside_a_survey(run), choices={their_model.TAKE: f"Take its {'cross sections, bridges and roughness' if s.get('method') == '1d' else 'channel and its bridges'} where there is one", their_model.LEAVE: "Leave it out: the river comes from the terrain"})
    if s.get("method") == "1d":
        s.add("river_fit", "The lengths and the roughness of that model in a dam failure", their_model.usual_fit(run),
              ("Your model came without a steady flow file. So OpenEAP takes it for one that was made for unsteady flow, and leaves both as they are. " if their_model.usual_fit(run) == their_model.AS_IS else "") +
              "Steady floods and dam failures run in two solvers of HEC-RAS, and they count the way over the plain differently. To fit them means: lengths beside the channel that hold no more water than the ground has room for, and a roughness with which the 100-year flood "
              "still loses as much height as in that model. At steep falls of the riverbed a slot 0.1 ft wide goes with it, which holds next to no water. A model that was calibrated in unsteady flow should stay as it is.",
              kind="choice", choices={their_model.FIT: "Fit both to the solver of the dam failure", their_model.AS_IS: "Leave both as they are in its files"}, advanced=True)
    s.add("survey_file", "Your surveyed cross sections of the river", survey.NONE, "None. If somebody has surveyed the channel, give the path of a table (.csv) with one row for each point and the columns section, x, y and elevation (feet NAVD88). "
          "x and y are longitude and latitude, or feet in the map projection above.", kind="text", check=lambda t: survey.usable(run, t))
    s.add("river_bed", "The bed of the river under the lidar's water", hidden_bed.LIDAR, "Lidar shows the water of the day it was flown, not the bed, so the floods come out a little high: the safe side for an EAP. The estimate lowers the channel by the depth of the river's "
          "average flow. At 52 dams the levels then lay around FEMA's instead of 0.8 ft above them, but 34% of FEMA's sections came out more than 1 ft too low, against 19% without it. A survey or FEMA's own model is better than either.",
          kind="choice", choices={hidden_bed.LIDAR: "Take the ground as the terrain shows it", hidden_bed.ESTIMATED: "Estimate how deep the water was"})
    box = reach.box_to(miles)
    s.add("terrain_ft", "Terrain grid", next((x for x in (3, 5, 8, 10, 15, 20, 30) if box / x**2 <= 60e6), 30), "Fine enough to hold the channel and the road banks; 3 ft is the full detail of 1 m lidar.",
          units="ft", low=1, high=100)


def _length(s: Sheet, reach) -> float:
    big, end = reach.large_river, reach.river_end
    limits = dict(units="miles", low=0.25, high=reach.length_mi, beyond=reach.no_further)
    if end is not None and end.wide_ft and (big is None or end.mile <= big.end_mi):
        return s.add("length_mi", "Length of river modeled", end.mile, f"To {end.water}. The stream comes out into it {end.open_from:g} miles below the dam, and at mile {end.mile:g} the water is at least {end.wide_ft:,.0f} ft "
                     f"wide. About {end.breach_cfs:,.0f} cfs of the breach flood get there on paper. The tide itself moves more than that through such water twice a day, so it has room for the flood. {end.fema} The research "
                     f"looked {reach.length_mi:g} miles down: a larger number here goes on along the river.", **limits)
    if big is None:
        why = "The reach searched below the dam. Go on until the breach adds less than 1 to 2 ft to the flood (FEMA P-946)."
        if end is not None and end.ends(reach.length_mi):
            why = f"The river {end.says} there. {end.fema}".strip()
        miles = s.add("length_mi", "Length of river modeled", reach.length_mi, why, **limits)
        s.var("length_mi").why += "".join(f" {x}" for x in reach.road_beyond(float(miles)))
        return miles
    return s.add("length_mi", "Length of river modeled", big.end_mi, f"To {big.name}, which the stream runs into {big.mile:g} miles below the dam. About {big.breach_cfs:,.0f} cfs of the breach "
                 f"flood get there on paper. That river carries {big.mean_cfs:,.0f} cfs on average and several times as much in most years, so it has room for the flood, and FEMA P-946 ends the "
                 f"study at such a river. The research looked {reach.length_mi:g} miles down: a larger number here goes on along the river.", **limits)


def _toe(s: Sheet, d, to: str) -> None:
    wall = d.dam_type in RIGID
    s.add("toe_ft", f"From the dam's centerline to the {to}", float(round((d.crest_width_ft or (10 if wall else 20)) / 2 + (1.0 if wall else 2.5) * d.height_ft, -1)),
          f"The foot of the dam: half the crest and a {'1' if wall else '2.5'} to 1 slope.", units="ft", low=0, high=5000)


def mesh_sqft(reach, margin: float, miles: float) -> float:
    """What the mesh will cover, before the first look has shown it: the screening corridor with the room beside it, and the side valleys."""
    return SIDE_VALLEYS * (reach.area_to(miles) + 2 * margin * miles * FT_PER_MI)


def _mesh(s: Sheet, run, reach) -> float:
    d = run.project.dam
    s.group = "2D flow area (mesh)"
    miles = _length(s, reach)
    width = reach.width_to(miles)
    margin = s.add("margin_ft", "Room beside the flood", float(max(300, round(0.15 * width, -2))), "The mesh reaches this far past the "
                   "flood on each side. A first look with large cells finds how far the flood really spreads, and the mesh covers that plus this room.", units="ft",
                   low=0, high=20000)
    full = mesh_sqft(reach, margin, miles)
    fits = [c for c in CELLS if full / c**2 <= MAX_CELLS and c >= width / 40] or CELLS[-1:]
    speed, begin = wave_speed(d.height_ft), reach.flood_start_hr(miles)
    hours = {k: reach.hours(k, miles, begin if k != "sunny_day" else 0.0) for k in ("sunny_day", "sdf_no_breach", "sdf")}

    def takes(c: float) -> float:
        return sum(timing.compute_s("2d", k, full / c**2, h, pick_step(c, speed)) for k, h in hours.items())

    wide = [c for c in fits if width / c >= LEAST_ACROSS] or fits[:1]
    pick = next((c for c in wide if takes(c) <= LONG_RUN_S), wide[-1])
    cell = s.add("cell_ft", "Cell size", float(pick), "", units="ft", low=5, high=2000)
    v = s.var("cell_ft")
    many = lambda c: f"about {full / c**2:,.0f} cells, {width / c:.0f} across the flood"  # noqa: E731
    v.why = (f"{pick:g} ft gives {many(pick)}, which is about {width:,.0f} ft wide{f'; your {cell:g} ft gives {many(cell)}' if cell != pick else ''}. The ground inside each cell still counts, because HEC-RAS "
             "keeps its full shape. Smaller cells show more and run longer"
             + (f": with {fits[0]:g} ft the runs would take {takes(fits[0]) / max(takes(pick), 1.0):.0f} times as long as with {pick:g}." if pick != fits[0] else "."))
    if run.record.get("breach.sunny_day.selected_method") is not None:
        s.add("sunny_day_cell_ft", "Cells for the sunny-day flood", 0, "0: OpenEAP decides. This flood is much narrower than the design flood, and where it is only two or three cells wide its "
              "water comes out 1 to 2 ft too low. So it gets a mesh of its own along the river, with cells of a sixth of the width it has in a first look, or as small as a run of a quarter of an "
              "hour allows. Enter the cell size from above to have one mesh for all runs.", units="ft", low=0, high=2000, zero="the size that OpenEAP picks")
    _toe(s, d, "mesh")
    _roughness(s, reach, flat=True)
    s.group = "2D flow area (mesh)"
    for key, label, val, hi in (("volume_tol", "Cell volume filter", 0.01, 1.0), ("area_fraction", "Smallest cell area fraction", 0.01, 1.0),
                                ("profile_tol", "Face profile filter", 0.01, 1.0), ("face_area_tol", "Face area filter", 0.01, 1.0),
                                ("conveyance_ratio", "Face conveyance ratio", 0.02, 1.0), ("laminar_depth", "Face laminar depth", 0.2, 5.0)):
        s.add(key, label, val, "HEC-RAS default.", low=0.0001, high=hi, advanced=True, units="ft" if key != "area_fraction" and key != "conveyance_ratio" else "")
    return cell


def _dam(s: Sheet, run) -> None:
    d = run.project.dam
    s.group = "Dam and reservoir"
    s.input("dam.crest_coefficient", "Top of dam weir coefficient", "Same number as in HEC-HMS.", low=1.5, high=4.0)
    usual = 10.0 if d.dam_type in RIGID else 20.0
    s.add("dam_width_ft", "Width of the crest", float(d.crest_width_ft or usual), "From the project." if d.crest_width_ft else
          f"Not known; {usual:g} ft is typical and has little effect.", units="ft", low=1, high=500)
    s.add("spillway", "Spillway", "in the dam's profile", "Each outlet is a low stretch in the dam's profile, as long as gives the same rating as in "
          "HEC-HMS. Change it on the HEC-HMS list.", kind="note")
    s.add("storage_curve", "Storage curve", "same as HEC-HMS", "Raised to NAVD88.", kind="note")


def _breach(s: Sheet, run, one: bool) -> None:
    d, rec = run.project.dam, run.record
    s.group = "Breach"
    wall = RIGID.get(d.dam_type)
    if wall:
        s.add("breach_ranges", "Size and time of the breach", NAMES[AGENCY], "The breach formulas come from banks of earth and rock that washed away. "
              + {"blocks": "Concrete and masonry dams lose blocks within minutes, and no formula tells how many. If you know which blocks can go, or if a part of the dam is an earth bank, enter the width below.",
                 "arch": "An arch leans on both sides of the valley and goes as a whole.", "crib": "A dam of timber cribs goes within minutes to an hour, and no formula tells how much of it."}[wall], kind="note")
    else:
        s.input("breach.selected_method", "Breach formula", "Froehlich 2008 fits the most recent set of failed dams. The others are in the breach "
                "gate for comparison.", kind="choice", choices=METHODS, computed="froehlich_2008")
    for sid in ("sdf", "sunny_day"):
        if rec.get(f"breach.{sid}.selected_method") is None:
            continue
        w, m = WORDS[sid], NAMES.get(str(rec.get(f"breach.{sid}.selected_method")), "")
        got = rec.get(f"breach.{sid}.suggested") or {}
        wide = {None: "average width less the side slopes.", "blocks": "half the length of the dam, the wide end. The blocks of a concrete dam are usually about 50 ft wide (USACE EM 1110-2-2200).", "crib": "four times the height of the dam.",
                "arch": "the whole dam: as long as its crest at the top, and narrower at the bottom like the valley."}[wall]
        s.add(f"{sid}_bottom_width_ft", f"{w}: bottom width", got.get("bottom_width_ft", rec.get(f"breach.{sid}.selected_bottom_width_ft")),
              f"{m}: {got.get('fitted') or wide}", units="ft", low=0, high=d.crest_length_ft)
        s.add(f"{sid}_side_slope", f"{w}: side slopes", got.get("z", rec.get(f"breach.{sid}.selected_z")), f"{m}, horizontal to 1 vertical.", low=0, high=5)
        s.add(f"{sid}_formation_hr", f"{w}: time to form", got.get("tf_hr", rec.get(f"breach.{sid}.selected_tf_hr")), f"{m}. Shorter gives a higher peak.",
              units="hr", low=0.02, high=48)
        mode = rec.get(f"breach.{sid}.suggested_mode") or rec.get(f"breach.{sid}.mode")
        filled = sid == "sunny_day" and rec.get("breach.sunny_day.calm_pool_elev_ft") is not None  # by the flood of a dam above
        s.add(f"{sid}_mode", f"{w}: how it fails", mode, "HEC-RAS's word for an opening that grows from the top of the dam down, as when a wall gives way. The water need not stand above the dam for it." if wall else
              ("The flood from above goes over the dam." if filled else "The design flood goes over the dam.") if mode == "overtopping" else
              ("Fair weather, so water erodes a pipe through the dam." if sid == "sunny_day" else "The design flood stays below the crest, so it fails by piping."),
              kind="choice", choices={"overtopping": "Overtopping", "piping": "Piping"})
        coef, of = {None: (2.6, "HEC-RAS default for an earth breach."), "arch": (3.1, "HEC's manual gives 3.1 to 3.3 for concrete arch dams."),
                    "crib": (2.6, "HEC-RAS default.")}.get(wall, (2.6, "HEC's manual gives 2.6 to 3.0 for concrete gravity dams."))
        s.add(f"{sid}_weir_coef", f"{w}: breach weir coefficient", coef, of, low=1.5, high=3.5)
        level = float(rec.get(f"breach.{sid}.failure_pool_elev_ft") if sid == "sdf" else sunny_day.calm(rec)[0])
        s.add(f"{sid}_trigger_ft", f"{w}: starts when the pool reaches", round(level - 0.1, 2),
              "Just under the highest pool HEC-HMS gives, so that it starts at the peak." if sid == "sdf" else
              f"Just under {sunny_day.at(d, run.project.breach)}, where the reservoir stands before anything happens. The flood from above comes first, and OpenEAP lets the dam fail when that has filled the reservoir to about "
              f"{float(rec.get('breach.sunny_day.failure_pool_elev_ft')):,.1f} ft." if filled else
              f"Just under {sunny_day.at(d, run.project.breach)}, so that it starts with the run.",
              units="ft, project datum")
    s.input("breach.bottom_elev_ft", "Bottom of the breach", "The streambed at the dam. The size and the time of the breach follow from its height, from here to the top of the dam. "
            "HEC-RAS cannot breach below the ground next to the dam, so where the lidar shows water or higher ground there, the model cuts it down to this level.", computed=d.streambed_elev_ft,
            units="ft, project datum", high=d.crest)
    s.add("breach_floor", "Clear the ground where the breach pours out", True, "The foot of the dam can still lie in the first cross sections. The breach goes on through it, down to its own "
          "bottom: otherwise the flood stands behind that sill and the run can go unstable." if one else "Cuts a slot along the foot of the dam down to the bottom of the breach, as long as the "
          "breach is wide at its top. HEC-RAS cannot breach below the lowest ground of the cells there, and a cell left on the hillside holds water above the pool.", kind="yesno")
    s.add("piping_coef", "Piping flow coefficient", 0.5, "HEC-RAS default is 0.5 to 0.6 for a rough hole.", low=0.2, high=1.0, advanced=True)
    s.add("progression", "How the breach grows", "linear", "A steady growth, the HEC-RAS default.", kind="choice",
          choices={"linear": "Linear", "sine": "Sine wave (slow, fast, slow)"})


def smaller_peak(run) -> float:
    """The smaller of the two breach peaks at the dam, cfs. 0 when none is worked out yet."""
    return min([float(q) for q in (run.record.get(f"breach.{k}.peak_outflow_cfs") for k in ("sunny_day", "sdf")) if q] or [0.0])


OUTLETS = {"slope": "The river's slope (normal depth)", "level": "A level that stays, like the sea's or a lake's"}
NEAR_SEA_MI = 25.0  # so near to the dam the sea is worth going on to


def calm_pool(run, v: dict) -> float:
    """The level of the lake when the sunny-day failure begins, on the project's datum. v: the values of the list."""
    return max(float(sunny_day.calm(run.record)[0] or 0.0), float(v.get("sunny_day_trigger_ft") or 0.0))


def runs_off(run, v: dict) -> float:
    """What the spillways let out while the lake stands at that level, cfs. Gates are shut on such a day."""
    d, level = run.project.dam, calm_pool(run, v)
    return sum(volumes.lets_out(o, level, d.crest) for o in d.outlets if not volumes.gated(o))


def _flows(s: Sheet, run, reach, one: bool) -> None:

    s.group = "Flows in and out"
    s.add("dam_inflow", "Flow into the reservoir", "from HEC-HMS", "The design flood HEC-HMS computed, hour by hour.", kind="note")
    sides, lost = len(reach.joining(float(s.get("length_mi") or reach.length_mi))), gaps.why(run.evidence(), "downstream.side_streams")
    s.add("side_inflows", "Side streams", "from HEC-HMS" if not lost else "not known", f"{sides} side stream{'s enter where each one meets' if sides != 1 else ' enters where it meets'} the valley. The sunny-day "
          "breach uses their average flow." if sides else "Their look-up failed, so the model runs without their water." if lost else "None found below the dam that bring water of their own.", kind="note")
    mean = "Average flow of the river (NHDPlus)." if reach.mean_flow else "Not known; too small to matter beside the breach."
    if (off := runs_off(run, s.values())) > max(reach.mean_flow, LEAST_CFS):  # a dam that holds back floods, or a pool above its spillway. Without that flow the lake sinks while the river settles, and the breach never opens
        s.add("sunny_inflow_cfs", "Sunny-day flow into the reservoir", float(f"{off:.4g}"), f"With the lake at {calm_pool(run, s.values()):,.1f} ft, where it stands when the dam fails, the spillways let out {off:,.0f} cfs. As much "
              f"comes in here, so that the lake stays at that level until then. The average flow of the river is {f'{reach.mean_flow:,.0f} cfs' if reach.mean_flow else 'not known'}.", units="cfs", low=0, high=1e6)
    else:
        s.add("sunny_inflow_cfs", "Sunny-day flow into the reservoir", reach.mean_flow, mean, units="cfs", low=0, high=1e6)
    end, miles = reach.river_end, float(s.get("length_mi") or reach.length_mi)
    there = end is not None and end.ends(miles)
    wide = end is not None and end.open(miles)
    stays = end.level_ft if there or wide else None
    known = end.level_ft if there or wide or end is not None and end.tidal(miles) else None
    why = ("The river's slope sets it where the river goes on: normal depth. A level that stays is for a river that ends in still water."
           + (" Whether this one does is not known, because the look-up of the streams failed: look at a map." if lost else ""))
    if (there or wide) and end.sea:
        why = ((f"The stream comes out into {end.water if end.wide_ft else 'open tidal water'} {end.open_from:g} miles below the dam, and there the tide sets the level, not the stream." if wide else
                f"The river reaches the sea {end.mile:g} miles below the dam, and there the sea sets the level, not the river.")
               + " HEC's Hydraulic Reference Manual takes a given level (a stage hydrograph) for a stream that flows into an estuary or bay."
               + (" OpenEAP found no tide station for it. Choose a level that stays, and enter that of high tide." if stays is None else "")
               + ("" if there else " The flood is larger than that water is sure to take in without rising, and a level that stays does not show a rise. The further down the river the model ends, the less that matters."))
    elif there and end.takes_all:
        why = (f"The river runs into {end.lake} {end.mile:g} miles below the dam, and there the water that stands in it sets the level, not the river's slope.")
    elif there and end.lake:
        why = (f"The river runs into {end.lake} {end.mile:g} miles below the dam, and there the lake sets the level, not the river. HEC's Hydraulic Reference Manual takes a given level (a stage hydrograph) for a stream "
               "that flows into a lake of known level.")
    elif there:
        why = f"{end.mile:g} miles below the dam the river {end.says}. If it is a lake, choose a level that stays, and enter the lake's."
    elif end is not None and end.tidal(miles):
        why = (f"The tide comes up this river to mile {end.tidal_from:g}, so it reaches the end of this model. The river's slope does not know it."
               + (f" Better model the river down to {end.water}, {end.mile:g} miles below the dam." if end.mile <= NEAR_SEA_MI else "")
               + (f" High tide stands at {known:g} ft NAVD88 there. Where the water at the end of the model comes out lower than that, choose a level that stays." if known is not None else ""))
    s.add("outlet", "Water level at the downstream end", "slope" if stays is None else "level", why, kind="choice", choices=OUTLETS)
    if s.get("outlet") == "level":
        about = f" ({end.about}). " if known is not None and end.about else ". "
        s.add("outlet_level_ft", "The level that stays there", known,
              "Of the sea at high tide, or of the lake that the river runs into, in feet NAVD88 like the lidar." if known is None else
              "The level at which it would hold the whole reservoir and a storm of 24 inches from all of the dam's watershed, measured in the lidar. The model holds it through the whole run, so it stands there from the start."
              if end.takes_all else f"The ordinary high water mark of {end.lake}, as the Corps of Engineers gives it{about}The model holds it through the whole run. On average the lake stands 1 to 3 ft lower. A storm can push its water up on one "
              "shore, on Lake Erie by several feet: FEMA's flood maps give those levels." if end.lake else
              f"High tide: mean higher high water, the average of the higher of each day's two high tides{about}The model holds it through the whole run. A storm from the sea can stand much higher: FEMA's flood maps give the "
              "levels of the coast for that.", units="ft NAVD88", low=-300, high=15000, ask=known is None)
    s.add("outlet_slope", "Slope at the downstream end", reach.slope_at(miles), "The river's slope there, for normal depth. It matters only near the end of the "
          "model.", low=0.00001, high=0.2, advanced=s.get("outlet") == "level")
    if one:
        old = (run.project.models.ras or {}).get("solver") == "fd"
        s.add("pilot_cfs", "Least flow in the river", float(f"{max(0.01 * smaller_peak(run) if old else 0.0, reach.mean_flow, LEAST_CFS):.2g}"), (
              "The finite difference solver gets unstable where the river runs nearly dry. HEC's rule of thumb is 1% of the peak flow, and never over 10%." if old else
              f"The river's average flow, and at least {LEAST_CFS:g} cfs. The finite volume solver takes a river that is nearly dry. More water would fill the low ground and the ponds above the roads "
              "before the flood comes.") + " The dam always lets this through, and the reservoir gets it on top of its inflow.", units="cfs", low=0.1, high=1e5)
    else:
        s.add("inflow_slope", "Slope where side streams enter", 0.01, "Spreads each inflow along its line; little effect.", low=0.0001, high=0.5,
              advanced=True)

    if one:
        s.add("banks", "Road and railroad banks across the valley", "open", "A bank holds the flood back. Leave them out only when the 1D model does not get stable with them; the water above each road then "
              "comes out too low, and the flood below too high and too early.", kind="choice", choices={"open": "In the model", "none": "Left out"}, advanced=True)
        s.add("through_roads", "Water through an open road", "each", "A cross section along the top of a road lets too much through where its opening is narrow: in a test valley the water above the road stood 15 ft high "
              "instead of 20, and with a weir of the shape of the bank and its opening 20. The cross section comes closer where the road leaves most of the valley open, and where the water below stands "
              "at 85% of the height above it. Blocked roads and those with a structure have formulas of their own.", kind="choice",
              choices={"each": "As a weir where the road holds the flood back, as a cross section elsewhere", "weir": "As a weir at every open road", "section": "As a cross section at every open road"}, advanced=True)
        s.add("bank_contraction", "Loss where the water narrows into an opening", 0.3, "HEC-RAS manual: 0.3 for a bridge, times the change in velocity head.", low=0, high=1, advanced=True)
        s.add("bank_expansion", "Loss where it widens below an opening", 0.5, "HEC-RAS manual: 0.5 for a bridge. Without these two the water above a bank comes out too low.",
              low=0, high=1, advanced=True)
    else:
        s.add("bank_faces", "Cell faces along road and railroad banks", True, "Lines the cells up along the top of each bank that stands 3 ft or more above the valley floor, as breaklines do. "
              "Without it part of the flood runs through the banks, and no culvert or bridge can be entered.", kind="yesno", advanced=True)
        s.add("breach_cells", "Reach of the cells right below the breach", BREACH_CELLS, "How far the mesh cells that a breach pours into reach beyond it, downstream and to both sides, in widths of the breach. HEC-RAS holds a "
              "breach back for the water in these cells, where its flow comes to rest. In short cells the water piles up by as much as 9 ft, and 7 to 14% too little gets out. In very long ones up to 12% too much does at the peak. "
              "Found by computing eight floods at five dams with the full flow equations through the breach as well: with 1.6 the two agree on average, and mostly within 8%. HEC's guide advises a longer cell there too. "
              "0: cells like all others.", units="breach widths", low=0, high=6, advanced=True)
        s.add("over_roads", "Water over a road", "each", "HEC's rule: the weir formula where the water falls over the road, the 2D equations where the road stands deep under water. In each other's place both are "
              "off. Over a road in Kansas where the water falls 8 ft the 2D equations held it 2.7 ft too low, and under the railroad below Lake Needwood they sent 1.5 times as much water through as fits. The weir "
              "formula jumps back and forth over a drowned road, or, with the exponent that steadies it, holds the water above the road too high: by 0.2 to 1.3 ft at ten roads of eight dams. An open road "
              "whose opening is less than two cells wide becomes a weir with the shape of its bank and opening, until the water below it stands at 85% of the height above it.", kind="choice",
              choices={"each": "2D equations where the flood drowns the road, weir formula elsewhere", "weir": "Weir formula at every road", "2d": "2D equations at every road"}, advanced=True)
        if s.get("over_roads") == "each":
            s.add("drowned_pct", "A road counts as drowned from", 70.0, "The height of the water below the road as a share of the height above it, both measured from the top of the road, when the water above stands highest in the first look at the flood. "
                  "The first look works in large cells and shows the water below a road lower than the final run does: it said 72 to 79% at two roads where the share came out at 90 and 91%. An open road counts as drowned from 15 points more, measured from the bottom of its opening.",
                  units="%", low=50, high=100, advanced=True)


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
    s.add("link_iterations", "Most iterations between reservoir and valley", 0, "HEC-RAS default. With more, HEC-RAS settles the flow between the two in every step. That takes two to four times as long, and at two "
          "dams it could then not solve the step in which the breach opens.",
          low=0, high=20, advanced=True)
    s.add("link_flow_tol_pct", "Flow tolerance of those iterations", 2.0, "Used only with the iterations above. A tight tolerance repeats nearly every step.", units="%",
          low=0.01, high=10, advanced=True)
    s.add("submergence_exponent", "Weir flow submergence exponent", 3.0, "1 to 3. With 1, the HEC-RAS default, the flow through the breach jumps from step to step once the water stands at "
          "about the same level on both sides, at two dams to 2.4 and 3.5 times the real peak. With 2 it still jumped after the peak. HEC's 2D manual advises 3 against that. A breach that stands deep in water then lets out less "
          "than by HEC's own curve. With the cells below it as OpenEAP lays them that agrees with the full flow equations on average, and 1 would let out 9% too much.", low=1, high=3, advanced=True)
    s.add("eddy", "Turbulence (eddy viscosity coefficient)", 0.0, "0 leaves turbulence out, the HEC-RAS default; it matters little for the depth.",
          low=0, high=10, advanced=True)
    fast = programs.fast_cores()[0]
    s.add("cores", "Processor cores", min(fast, MOST_CORES), "0 uses all of them. HEC-RAS splits every step evenly and waits for the slowest core, so slow cores beside fast ones cost time. On a laptop with 4 of each "
          "the same flood took 96 seconds on 4 cores, 141 on all 8 and 163 on one." + (f" This computer has {fast} fast ones." if fast else "")
          + " More than 8 bring nothing in HEC's own tests with 7,000 to 23,000 cells.", low=0, high=64, advanced=True)


def _fast_minutes(run, forms: list[float]) -> Optional[float]:
    """How fast a flood leaves the dam: the minutes in which the breach forms (forms), or in which the reservoir would run out at the peak flow. The shortest of them."""
    fast = list(forms)
    for k in ("sdf", "sunny_day"):
        acft, cfs = (float(run.record.get(f"breach.{k}.{x}") or 0.0) for x in ("vw_acft", "peak_outflow_cfs"))
        if acft > 0 and cfs > 0:
            fast.append(acft * 43560.0 / cfs / 60)
    return min(fast, default=None)


def _runs(s: Sheet, run, reach, miles: float, one: bool) -> None:
    s.group = "Runs and output"
    forms = [float(x.value) * 60 for x in s.vars if x.key in ("sdf_formation_hr", "sunny_day_formation_hr") and x.value is not None]
    fast = _fast_minutes(run, forms)
    every = 1 if one else next((m for m in (5, 2) if OUTPUTS * m <= (fast or 60.0)), 1)
    s.add("mapping_min", "Map output every", every, "Arrival times go on the maps to 5 minutes." if one or every == 5 else f"The breach forms, or the reservoir runs out, {'within a minute' if fast < 1.5 else f'in {fast:.0f} minutes'}. Longer steps "
          "between the outputs would miss the flood's peak, and the peak flows in the first mile below the dam would come out too low.", units="min", kind="choice", choices={x: str(x) for x in (1, 2, 5, 10, 15, 30)})
    step = float(s.get("step_s"))
    often = ras_files.written_s(step, min(60 * (fast or 30.0) / 30, 60.0))  # at least 30 values in that time, as far as the computation step allows it
    s.add("hydrograph_s", "Flow at the dam every", often, "The flood leaves the dam within minutes, and longer steps between the values would cut off its peak." if often < 60 else
          "Fine enough for the peak at the dam." if step in STEPS else f"HEC-RAS writes it only after a whole number of computation steps, and {step:g} s fit into no shorter time that it has. "
          f"With a computation interval of {max(x for x in STEPS if x < step):g} s the peak at the dam would show better.", units="s", kind="choice",
          choices={x: f"{x:g}" for x in ras_files.WRITES if x <= 600}, advanced=True)
    begin = s.add("sdf_start_hr", "Design flood runs: start", reach.flood_start_hr(miles, float(s.get("pilot_cfs")) if one else None), "Hours into the HEC-HMS storm. Before this the dam and the side "
                  "streams bring 1% of the storm's water at most, so starting there saves computing time. Later, the ponds above the roads would miss water." + (
                      " A river in 1D starts as if its first flow had run for ever, so the run also begins before the dam lets more through than the least flow in the river. With more, those ponds would be full at the start."
                      if one else "") + " The pool starts where HEC-HMS has it then.", units="hr", low=0, high=1000)
    s.add("sdf_hours", "Design flood runs: length", reach.hours("sdf", miles, begin), "Until the pool peaks, the breach forms and the flood passes "
          "the end of the model, plus 2 hours. Longer where the side streams' own floods reach that end later. Blocked roads hold a flood up. In 2D the first look shows how long it really takes, and the runs are "
          "made as long as that. A 1D model is run again for longer if the water at the lower end is still near its highest. If you set the length yourself, it stays.", units="hr", low=0.5, high=500)
    s.add("sunny_day_hours", "Sunny-day run: length", reach.hours("sunny_day", miles), "An estimate of when the breach flood has passed the end of the "
          "model. If the water is still rising then, OpenEAP runs it again for longer, unless you set the length yourself.", units="hr", low=0.5, high=500)


def _sections(s: Sheet, run, reach) -> None:
    from .ras1d import spacing

    d = run.project.dam
    s.group = "Cross sections"
    miles = _length(s, reach)
    own = reach.upto(miles)
    depth = float(np.median([x["depth_ft"] for x in own]))
    x, y = own[0], own[-1]
    slope = max((x["ground_ft"] - y["ground_ft"]) / max(y["station_ft"] - x["station_ft"], 1.0), 1e-4) if "ground_ft" in x else reach.end_slope
    gap = spacing(depth, slope)
    s.add("xs_spacing_ft", "Distance between cross sections", gap, f"Samuels' rule, 0.15 of the depth over the slope of the bed ({0.15 * depth / slope:,.0f} ft here), but no more than "
          "500 ft, because the front of a breach flood is steep. Closer at the dam, beside road banks and where the streambed falls steeply.", units="ft", low=50, high=5000)
    s.add("xs_closest_ft", "The least distance between cross sections where the bed falls steeply", 100.0, "Samuels' rule with the slope and the depth of each place would put them even closer "
          "at a sudden drop, but sections closer than this cross each other in the bends.", units="ft", low=25, high=5000, advanced=True)
    s.add("margin_ft", "Room beside the flood", float(max(500, round(0.25 * reach.width_to(miles), -2))), "How far past the screening flood a cross section may go to find high ground.",
          units="ft", low=0, high=20000)
    s.add("xs_rise", "Height of the ends above the flood", 0.3, "The sections go up both valley sides to this much of the flood's depth above it (at least 5 ft). If the water "
          "still reaches an end, OpenEAP makes them longer and runs again.", units="of the depth", low=0.05, high=5)
    _toe(s, d, "first cross section")
    s.add("htab_ft", "Step of the sections' property tables", 0.5, "HEC-RAS looks up area and conveyance by level; it keeps 100 levels per section, so a tall one gets a larger step.",
          units="ft", low=0.05, high=5, advanced=True)
    _roughness(s, reach)


def _compute_1d(s: Sheet, run) -> None:
    d = run.project.dam
    s.group = "Computation"
    solver = s.add("solver", "Solution method", "fv", "Finite volume (new in HEC-RAS 6.0) copes with a sudden flood in a nearly dry river. Finite difference, the older 1D method, is quicker "
                   "but goes unstable there more often and needs more water in the river. If the one chosen here does not finish, OpenEAP tries a shorter interval and then the other one, and says so.",
                   kind="choice", choices=SOLVERS)
    speed = wave_speed(d.height_ft)
    gap = min(100.0, s.get("xs_spacing_ft")) if solver == "fv" else 0.5 * s.get("xs_spacing_ft")
    s.add("step_s", "Computation interval", pick_step(gap, speed), ("The flood crosses no more than the shortest distance between two sections, at the dam, per step" if solver == "fv" else
                                                                    "The flood crosses half the distance between two sections per step") + f" at {speed:.0f} ft/s. Shorten it if the run is unstable.", units="s", kind="choice", choices={x: f"{x:g}" for x in SECONDS})
    s.add("warmup_hr", "Time for the river to settle before each run", 3.0, "HEC-RAS first runs this long at the flows of the start, those of a day without a storm, with what the dam lets go coming into the reservoir, so that "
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
    s.add("submergence_exponent", "Weir flow submergence exponent", 2.0, "1 to 3. With 1, the HEC-RAS default, the flow through a breach that stands deep in water jumps now and then, by up to 15% of "
          "its peak. 2 stops that and lets out nearly as much. Where the breach stands deep in water at its peak, more holds back more: at a dam in Nebraska the peak was 8% lower with 2 than with 1, and 13% lower with 3.",
          low=1, high=3, advanced=True)
    s.add("cores", "Processor cores", 1, "In 1D more cores only cost time: the same flood at Lake Needwood took HEC-RAS's solver 6 seconds on one core, 10 on two and 17 on four. 0 uses all of them.", low=0, high=64,
          advanced=True)
