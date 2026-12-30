"""From what is wrong to what can be done about it: the ways out of each problem as changes to OpenEAP's own variable lists, and the question for the user.

Nothing here changes a model. Each Fix says what it would set, what that does to the flood, and of which kind it is:

    numerics   how HEC-RAS computes. The flood that goes in stays the same, so OpenEAP may try it by itself when a run has stopped
    input      a value the flood depends on. Only the user decides
    geometry   the mesh, the cross sections, the ground. Only the user decides

A value that the user has changed on the lists is the first suspect: the first way out is then back to OpenEAP's suggestion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

from ..hec import ras_settings as RS
from ..hec import settings as ST
from ..hec.ras_files import MOST_BEFORE_DOUBLE
from .finding import Finding, Fix, Option, Question

NUMERICS = {"step_s", "adjust_step", "courant_max", "courant_min", "double_after", "theta", "ws_tol_ft", "volume_tol_ft", "sa_tol_ft", "max_iterations", "link_iterations", "link_flow_tol_pct",
            "submergence_exponent", "eddy", "cores", "equation", "solver", "friction", "structure_factor", "mapping_min", "warmup_hr", "timestep_min", "sunny_day_hours", "sdf_hours", "table_step_ft"}
GEOMETRY = {"cell_ft", "sunny_day_cell_ft", "margin_ft", "xs_spacing_ft", "xs_rise", "length_mi", "toe_ft", "terrain_file", "terrain_use", "terrain_ft", "river_model", "river_fit", "survey_file", "river_bed", "roads", "over_roads", "through_roads", "drowned_pct", "banks", "bank_faces", "breach_cells", "breach_floor", "channel_ft",
            "method", "htab_ft", "opening_ft", "reach_mi"}
AGAIN = "Have OpenEAP write the model again and run it"
KEEP = "Keep it as it is"


@dataclass
class Desk:
    """What the ways out are worked out from. sheets: the variable lists by program; empty for a model that OpenEAP did not make."""
    sheets: dict[str, ST.Sheet] = field(default_factory=dict)
    datum: float = 0.0  # NAVD88 minus the project's own elevations
    made_here: bool = True  # OpenEAP wrote the model, so it can write it again
    log: list[dict] = field(default_factory=list)  # what was changed before (doctor.log)
    peak_cfs: float = 0.0  # the smaller of the two breach peaks at the dam
    end: Any = None  # hec.longer.Longer: what the floods still do at the end of the model, and how long it should be

    def var(self, key: str, program: str = "ras") -> Optional[ST.Var]:
        s = self.sheets.get(program)
        return next((v for v in s.vars if v.key == key), None) if s is not None else None

    def value(self, key: str, program: str = "ras") -> Any:
        v = self.var(key, program)
        return None if v is None else v.value

    def number(self, key: str, program: str = "ras") -> float:
        try:
            return float(self.value(key, program))
        except (TypeError, ValueError):
            return math.nan

    def to(self, key: str, value: Any, why: str, program: str = "ras", sure: float = 0.6, more: Optional[dict] = None, was: str = "") -> Iterator[Fix]:
        """The way out that sets one variable, when it is on the list and this is a change. more: other variables that go along, None: back to the suggestion. was: what the run had, where the list leaves it to OpenEAP."""
        v = self.var(key, program)
        if v is None:
            return
        if value is not None:
            try:
                value = ST.coerce(v, value)
            except ValueError:
                return
            if ST.same(value, v.value):
                return
            if ST.same(value, v.suggested) and not v.ask:
                value = None  # shown as the suggestion, and not twice
        elif not v.changed:
            return
        new = v.suggested if value is None else value
        units = " s" if v.key == "step_s" else f" {v.units}" if v.units and v.kind == "number" else ""
        shown, old = (v.zero if v.zero and x == 0 else f"{ST.show(v, x)}{units}" for x in (new, v.value))
        label = f"{v.label}: {shown} instead of {was if was and v.zero and v.value == 0 else old}" + (" (OpenEAP's suggestion)" if value is None and not (v.zero and new == 0) else "")
        also = {k: x for k, x in (more or {}).items() if self.var(k, program) is not None and (x is not None or self.var(k, program).changed)}
        yield Fix(label, {program: {key: value, **also}}, why, kind=kind_of(key), sure=sure)


def kind_of(key: str) -> str:
    return "numerics" if key in NUMERICS else "geometry" if key in GEOMETRY or key.startswith("road_") else "input"


# ------------------------------------------------------------------ the ways out of each problem

WAYS: dict[str, Callable[[Finding, Desk], Iterator[Fix]]] = {}


def way(*ids: str):
    def add(f):
        for i in ids:
            WAYS[i] = f
        return f
    return add


def _step(d: Desk, most: float) -> Optional[float]:
    """The longest interval OpenEAP suggests in HEC-RAS that is no longer than this."""
    return max([s for s in RS.STEPS if s <= most * 1.0001], default=None) if math.isfinite(most) else None


def _cells(want: float) -> Optional[float]:
    return max([c for c in RS.CELLS if c <= want * 1.0001], default=RS.CELLS[0]) if math.isfinite(want) else None


SUBMERGED = ("Steadies the flow through the breach, and over a road, once the water stands at about the same level on both sides, as HEC's 2D manual advises. The peak at the dam stays the same, unless the breach stands "
             "deep in water just then: it can come out lower by up to a seventh. Above a road deep under water the level then comes out up to about a foot too high. The 2D equations are the better way over such a road.")
SUBMERGED_1D = "Steadies the flow through a breach that stands deep in water. If it does so at its peak, that peak comes out lower, at a dam in Nebraska by 6%."
DROWNED = "HEC-RAS then computes the water over a road that the flood drowns with the 2D equations, as HEC's 2D manual advises. There the weir formula jumps from step to step or holds the water above the road too high."
CALM = "Only how HEC-RAS computes changes, not the flood that goes in. "


def _calm(d: Desk, x: float) -> str:
    """What an interval x times shorter costs. In 2D HEC-RAS settles a shorter one in fewer rounds: with half of it nine floods at five dams took 0.7 to 1.7 times the processor time, and the one in the middle as much as before."""
    return CALM + ("The run takes hardly longer: HEC-RAS settles a shorter interval in fewer rounds." if d.value("method") == "2d" else f"The run takes about {x:.0f} times as long.")


def _shorter(d: Desk, by: float = 2.0, sure: float = 0.7) -> Iterator[Fix]:
    now = d.number("step_s")
    s = _step(d, now / by)
    if s and s < now:
        yield from d.to("step_s", s, _calm(d, now / s), sure=sure)


@way("step_long")
def _(f, d):
    want = _step(d, f.numbers.get("expected", math.nan)) or _step(d, d.number("step_s") / 3)
    if want:
        yield from d.to("step_s", want, _calm(d, max(d.number("step_s") / want, 1.0)), sure=0.9)
    yield from d.to("adjust_step", True, "HEC-RAS then shortens the interval by itself while the water is fast.", sure=0.7)


@way("dam_flow_apart")
def _(f, d):
    yield from d.to("structure_factor", 3, "The remedy that HEC names for flows over a structure that do not settle. At a dam in New Hampshire the two flows then agreed all the way.", sure=0.9)
    yield from _shorter(d, 2.0, 0.6)


@way("friction_1d")
def _(f, d):
    yield from d.to("solver", "fd", "The finite difference solver uses HEC-RAS's own tables of the cross sections. It is less stable where a flood runs into a nearly dry river.", sure=0.6)


@way("ras_unstable", "oscillation", "not_converged", "flow_jump_1d")
def _(f, d):
    one = d.value("method") == "1d"
    if one:
        yield from d.to("solver", "fv", "Finite volume stays stable where a flood runs into a nearly dry river. The flood that goes in stays the same.", sure=0.8)
        yield from d.to("structure_factor", 3, "HEC's remedy for a flow over a dam or a road that does not settle. It changes the flow of a dam break by less than 0.1%.", sure=0.78)
        now = d.number("xs_spacing_ft")
        if f.id != "not_converged" and now > 150:
            yield from d.to("xs_spacing_ft", max(round(now / 2, -1), 100.0), "A small flood swings where the stream falls by feet between two cross sections. In Nebraska closer ones calmed it, and the peaks changed by 1 to 4%. "
                            "The run takes about twice as long.", sure=0.7)
    elif f.id == "oscillation":
        yield from d.to("submergence_exponent", 3, SUBMERGED, sure=0.85)
        yield from d.to("over_roads", "each", DROWNED, sure=0.8)
    yield from _shorter(d, 2.0, 0.75)
    if one:
        yield from d.to("submergence_exponent", 3, SUBMERGED_1D, sure=0.5)
        yield from d.to("method", "2d", "A 2D model has no cross sections that can work against each other, and it handles steep streams much better. It takes longer to run.", sure=0.5)
        if f.id == "ras_unstable" and d.number("pilot_cfs") > 0:
            yield from d.to("pilot_cfs", float(f"{max(2 * d.number('pilot_cfs'), 0.01 * d.peak_cfs):.2g}"), "More water in the river before the flood keeps the solution calm. HEC's rule of thumb is 1% of "
                            "the peak, and never over 10%. It leaves the flood less room in low ground and above the roads.", sure=0.45)
    else:
        yield from d.to("submergence_exponent", 3, SUBMERGED, sure=0.45)
        yield from d.to("breach_floor", True, "Clears the ground where the breach pours out, so that no cell there holds water above the pool.", sure=0.5)


FAR_CELLS = ("Cells right below the breach that reach into the water beyond the foot of the dam, as HEC advises, and as far as HEC-RAS then agrees best with the full flow equations. At a dam in Nebraska the peak at the dam "
             "rose by 8%. The model's mesh changes, and every flood is computed again.")


@way("breach_drowned")
def _(f, d):
    one, now = d.value("method") == "1d", d.number("submergence_exponent")
    if not one:
        yield from d.to("breach_cells", RS.BREACH_CELLS, FAR_CELLS, sure=0.85)
    if now > 2:
        yield from d.to("submergence_exponent", 2, "HEC-RAS then holds back about half as much." + (" The flow at the dam can jump from step to step after the peak. OpenEAP looks for that, and takes the flow from the reservoir then."
                        if not one else ""), sure=0.75)
    if one:
        yield from d.to("submergence_exponent", 1, "HEC's own curve, HEC-RAS's default. The flow at the dam can then jump now and then, by up to 15% of its peak. OpenEAP looks for that.", sure=0.7)


@way("breach_piled")
def _(f, d):
    yield from d.to("breach_cells", RS.BREACH_CELLS, FAR_CELLS, sure=0.9)
    if d.number("submergence_exponent") > 2:
        yield from d.to("submergence_exponent", 2, "HEC-RAS then holds the breach back about half as much. The flow at the dam can jump from step to step after the peak. OpenEAP looks for that, and takes the flow from the "
                        "reservoir then.", sure=0.5)


@way("breach_uneven")
def _(f, d):
    if d.value("adjust_step"):
        most = 60 if d.number("double_after") < 60 else MOST_BEFORE_DOUBLE
        if d.number("double_after") < most:
            yield from d.to("double_after", most, "HEC-RAS then lengthens its interval after the breach has formed, and the breach opens evenly. Only how it computes changes, not the flood that goes in.", sure=0.9)
        yield from d.to("adjust_step", False, "HEC-RAS then keeps one interval, and the breach opens evenly. Only how it computes changes, not the flood that goes in.", sure=0.8, more={"step_s": _step(d, d.number("step_s") / 2)})
    yield from _shorter(d, 2.0, 0.6)


@way("double_count")
def _(f, d):
    yield from d.to("double_after", MOST_BEFORE_DOUBLE, "The largest number that HEC-RAS takes. Only how it computes changes, not the flood that goes in.", sure=0.95)
    yield from d.to("adjust_step", False, "HEC-RAS then keeps one interval, and the breach opens evenly. Only how it computes changes, not the flood that goes in.", sure=0.6)


@way("courant_pair")
def _(f, d):
    yield from d.to("courant_min", f.numbers.get("expected"), "Less than half of the upper number, as HEC asks. Only how HEC-RAS computes changes, not the flood that goes in.", sure=0.95)


@way("start_jump")
def _(f, d):
    now = d.number("warmup_hr")
    yield from d.to("warmup_hr", 3.0 if now < 3 else 2 * now, "HEC-RAS then lets the river settle at its first flows before the clock starts. The flood that goes in stays the same; the run takes a little longer.", sure=0.85)
    yield from _shorter(d, 2.0, 0.3)


@way("flow_flips")
def _(f, d):
    if d.value("method") != "1d":
        yield from d.to("submergence_exponent", 3, SUBMERGED, sure=0.92)
        yield from d.to("breach_floor", True, "The water that goes over or through the dam can then leave the first cells below it.", sure=0.9)
        if d.value("adjust_step"):
            yield from d.to("courant_min", 0.1, "HEC-RAS then lengthens its interval only when the water is slow everywhere. Only how it computes changes, not the flood that goes in.", sure=0.85)
    yield from _shorter(d, 2.0, 0.6)


@way("flow_backwards")
def _(f, d):
    yield from d.to("submergence_exponent", 3, SUBMERGED if d.value("method") != "1d" else SUBMERGED_1D, sure=0.7)
    yield from _shorter(d, 2.0, 0.6)


@way("volume_error")
def _(f, d):
    if d.value("method") != "1d":
        yield from d.to("submergence_exponent", 3, SUBMERGED + " At two small reservoirs that halved the water it made.", sure=0.8)
    yield from _shorter(d, 2.0, 0.65)
    if d.value("method") == "1d" and d.number("xs_spacing_ft") > 150:
        yield from d.to("xs_spacing_ft", max(round(d.number("xs_spacing_ft") / 2, -1), 100.0), "In Indiana HEC-RAS emptied a short stretch right below a closed road and made water there. With closer cross sections it did not. "
                        "The run takes about twice as long.", sure=0.6)


@way("reservoir_tolerance")
def _(f, d):
    yield from d.to("sa_tol_ft", None, "HEC-RAS then balances the reservoir in every step. At a dam in Nebraska the water that came from nowhere fell from 3% to 0.1%, in the same time.", sure=0.9)


@way("tolerance_loose")
def _(f, d):
    more = {k: None for k in ("volume_tol_ft", "max_iterations")}
    yield from d.to("ws_tol_ft", None, "HEC-RAS then works each step out as exactly as it should.", sure=0.9, more=more)
    yield from d.to("max_iterations", None, "HEC-RAS then has enough tries for each step.", sure=0.85)


@way("diffusion")
def _(f, d):
    yield from d.to("equation", 1, "The full equations keep the momentum of the water, as HEC asks for a dam break. The run takes longer.", sure=0.95)


@way("cells_coarse")
def _(f, d):
    want, now = _cells(f.numbers.get("expected", math.nan)), d.number("cell_ft")
    if f.numbers.get("least"):  # it has the smallest cells that OpenEAP lays
        yield from d.to("method", "1d", "Cross sections follow a stream of any width. The two design floods then run in 1D as well.", sure=0.5)
    elif f.run == "sunny_day" and d.var("sunny_day_cell_ft") is not None:  # that flood is much narrower than the others and has a mesh of its own
        now = f.numbers.get("has", now)
        yield from d.to("sunny_day_cell_ft", None, "OpenEAP then measures how wide this flood is, and gives it a finer mesh of its own along the river. The other runs keep theirs.", sure=0.9)
        if want and want < 0.9 * now:
            yield from d.to("sunny_day_cell_ft", want, f"Only this flood gets the smaller cells, on a mesh of its own along the river. That run takes some {max((now / want) ** 2 * 1.5, 2.0):.0f} times as long.", sure=0.85,
                            was=f"the {now:g} ft that OpenEAP picked")
    elif want and want < now:
        yield from d.to("cell_ft", want, f"The flood then has a shape. About {(now / want) ** 2:.0f} times as many cells, and a run some {(now / want) ** 2 * 1.5:.0f} times as long.", sure=0.85, more={"step_s": None})


@way("mesh_narrow")
def _(f, d):
    now = d.number("margin_ft")
    yield from d.to("margin_ft", round(max(2.0 * now, now + 500.0), -2), "The mesh then reaches further up both sides, so that the water ends on dry ground.", sure=0.85)


@way("sections_narrow")
def _(f, d):
    now, theirs = d.number("margin_ft"), bool(f.numbers.get("fema"))
    if not theirs:  # their_model.py makes FEMA's as long as there is room, whatever the list says
        yield from d.to("margin_ft", round(max(2.0 * now, now + 500.0), -2), "The cross sections may then go further to find high ground.", sure=0.8,
                        more={"xs_rise": min(max(2.0 * d.number("xs_rise"), 0.6), 2.0)} if d.number("xs_rise") > 0 else None)
    yield from d.to("method", "2d", "Where the water leaves the valley no cross section can hold it. 2D follows it." + (" But it stands on the lidar, not on FEMA's cross sections, so FEMA's levels no longer confirm it." if theirs else ""), sure=0.6)


@way("sections_sparse")
def _(f, d):
    want = f.numbers.get("expected", math.nan)
    if want == want:
        yield from d.to("xs_spacing_ft", round(max(want, 100.0), -1), "The steep front of the flood then keeps its shape. The run takes longer in proportion.", sure=0.8)


@way("wide_plain_1d")
def _(f, d):
    yield from d.to("method", "2d", "2D lets the flood find its own way over the plain. The peak below that place comes out higher, which is the safe side. It takes longer to run.", sure=0.9)


@way("fall_under_road")
def _(f, d):
    yield from d.to("method", "2d", "2D has no cross section above the road that the flow can shoot through. It takes longer to run.", sure=0.8)


@way("fall_held_high")
def _(f, d):
    yield from d.to("method", "2d", "2D goes over such an edge cell by cell, without cross sections. It takes longer to run.", sure=0.7)


@way("steep_1d")
def _(f, d):
    yield from d.to("method", "2d", "HEC's manual calls 2D the easy way to model steep streams: its solver goes from fast to slow flow and back without swinging. It takes longer to run.", sure=0.9)
    yield from d.to("solver", "fv", "Finite volume goes through fast flow and jumps better than finite difference. The flood that goes in stays the same.", sure=0.6)


def _on_a_map(f: Finding, d: Desk) -> str:
    """The place of a finding as one types it into a map on the web."""
    p = f.places[0] if f.places else None
    try:
        from pyproj import Transformer

        lon, lat = Transformer.from_crs(int(d.value("epsg")), 4326, always_xy=True).transform(p.x, p.y)
        return f"{lat:.5f}, {lon:.5f}" if math.isfinite(lat) else ""
    except (AttributeError, TypeError, ValueError):  # a run that was measured before places had coordinates, or a model without a projection
        return ""


@way("road_holds", "flood_stopped")
def _(f, d):
    if f.numbers.get("ground"):
        at = _on_a_map(f, d)
        yield Fix("Find out how high the streambed lies at the foot of the dam", {}, "", f"The dam's drawings show it, or a look at the place{f' ({at} on any map)' if at else ''}. If it lies higher than the bottom of the breach, "
                  "enter that level as the bottom of the breach. If a creek or a culvert is there that the terrain does not show, take a terrain of your own that holds it, or compute the flood in 1D as well: "
                  "there the creek is cut down to the bottom of the breach.", "by hand", 0.7)
        return
    if f.numbers.get("fema"):  # OpenEAP's list of roads has no bridge of FEMA's
        yield Fix("If the bank can wash out, run the floods once more without this bridge", {}, "", "In HEC-RAS open the Geometric Data window, press Brdg/Culv, choose this bridge, and take 'Delete Bridge and/or Culvert' from its Options menu. Save the "
                  "geometry and compute the plans there. OpenEAP then sees that the model was changed and asks which floods it shall take. Without the bridge more water comes to the people below it, with the bridge it stands deeper above it.",
                  "by hand", 0.7)
        return
    if f.numbers.get("road") == 0.0:  # no answer about roads opens it
        at = _on_a_map(f, d)
        if f.about:  # doctor._at_dams: a dam on record that the lidar search did not take
            yield Fix(f"Check the height and the place on record of the dam there ({f.about})", {}, "", f"The lidar shows something else{f' ({at} on any map)' if at else ''}. Correct them in guided setup under 'Another dam on the stream'. "
                      "OpenEAP then looks for the dam in the lidar again, takes it into the model, and can compute its failure in the same run.", "by hand", 0.8)
            return
        yield Fix("Find out what stands there. If it is another dam, enter it", {}, "", f"OpenEAP knows no {'' if f.numbers.get('beside') else 'road and no '}other dam at this place{f' ({at} on any map)' if at else ''}. If it is a dam, enter it in guided "
                  "setup under 'Another dam on the stream', or with `openeap dams project.yaml --add NAME`. OpenEAP then asks whether it fails too, and its water comes into the flood. If it is only a bank, look for "
                  "an opening through it that the flood finds clear, or for a bank so low or thin that the flood washes it out.", "by hand", 0.7)
        return
    if f.numbers.get("open"):  # in the model, and still it holds the flood back
        to = "Press 'Change the roads' on the page of the HEC models" if d.value("roads") == "each" else ("On the page of the HEC models answer the question about the roads with 'Road by road'. Set each one to open or "
                                                                                                         "blocked as you want it")
        if f.id == "road_holds" or f.numbers.get("guess"):
            this = "each of these roads" if " " in f.about else "this road"
            yield Fix("Enter how wide the opening really is", {}, "", f"{to}, and type the width of the opening under {this}. 'See it from above' shows it on a satellite image, where it can be measured.", "by hand", 0.8)
        else:
            yield Fix("If the bank can wash out, enter a wider opening", {}, "", f"{to}, and give this road an opening as wide as the part of its bank that would go. HEC-RAS then lets the water through from the start. "
                      "The pond that a bank lets go when it fails is not in that flood.", "by hand", 0.7)
        return
    own = {f"road_{k}": "both" for k in f.about.split() if d.var(f"road_{k}") is not None}
    changes = own if d.value("roads") == "each" else {"roads": "both"} if d.value("roads") in ("blocked", "bridges") else {}
    if changes:
        yield Fix("Run it both ways, blocked and open, and keep the worse at every place", {"ras": changes}, "The maps then hold whether debris closes the openings or not. HEC-RAS computes every flood twice, so it takes twice as long.",
                  kind="geometry", sure=0.9)


@way("lost_over_levees")
def _(f, d):
    yield from d.to("method", "2d", "2D follows the water behind the levee too, and maps it. It takes longer to run.", sure=0.8)
    yield Fix("In HEC-RAS, give the water a place to go", {}, "", "Open the Geometric Data window and the lateral structure, set its tailwater connection to a storage area or a 2D flow area that covers the land behind the levee, and compute the plans "
              "there." + (" OpenEAP then sees that the model was changed and asks which floods it shall take." if d.var("method") is not None else ""), "by hand", 0.6)


@way("bank_leaks")
def _(f, d):
    yield from d.to("bank_faces", True, "The sides of the cells then lie along the top of every bank, so nothing gets past below it. HEC-RAS lays out the mesh again and computes every flood anew.", sure=0.9)


@way("changed_by_hand", "hms_changed_by_hand")
def _(f, d):
    yield Fix("Go on with OpenEAP's own model", {"run": {"write": True}}, "OpenEAP writes its model again and has it computed. The changed model stays, whole, in a folder of its own beside it. If one of the "
              "changes is right, set it in OpenEAP first: nearly every number of the model is on the page of HEC models, and from there the report carries it with your reason.", kind="numerics", sure=0.8)
    if f.numbers.get("ready"):
        yield Fix("Take the run as it was changed", {"run": {"take": True}}, "The maps, the tables and the plan get the floods of the changed model. HEC-RAS does not run for that. The report names every change, and "
                  "whoever approves the model approves these changes with it. The next run of HEC-RAS from OpenEAP takes OpenEAP's own model again.", kind="input", sure=0.7)


@way("results_gone")
def _(f, d):
    yield Fix("Have HEC-RAS compute them again", {"run": {"write": True}}, "OpenEAP writes the model again, HEC-RAS computes every flood that is not there, and the checks look them over. Where nothing was changed, the floods come "
              "out the same.", kind="numerics", sure=0.8)


@way("dam_overtopped")
def _(f, d):
    key = f"cascade_dams.{f.about}.include"
    if d.var(key) is not None and not d.value(key):
        yield Fix("It fails too: compute its breach in the same run", {"ras": {key: True}}, "FERC and FEMA take an earth dam that is overtopped to fail. Its breach starts when the flood reaches its top, and the maps then hold the water of both dams.",
                  kind="geometry", sure=0.9)


@way("run_short")
def _(f, d):
    key = "sunny_day_hours" if f.run == "sunny_day" else "sdf_hours"
    now = d.number(key)
    if now == now:
        yield from d.to(key, math.ceil(max(1.75 * now, now + 2) * 2) / 2, "The flood then gets through the whole model before the run ends.", sure=0.9)


@way("road_drowned")
def _(f, d):
    if d.value("over_roads") == "weir":
        yield from d.to("over_roads", "each", DROWNED, sure=0.9)
    else:
        yield from d.to("drowned_pct", 50, "More roads then count as drowned, and HEC-RAS computes the water over them with the 2D equations.", sure=0.85)
    yield from d.to("over_roads", "2d", "HEC-RAS then computes the water over every road, and through every open one, with the 2D equations, also where it falls freely. There they let too much through.", sure=0.4)


@way("squeezed")
def _(f, d):
    for key in ("over_roads", "through_roads"):  # 2D, 1D
        yield from d.to(key, "each", "The opening of an open road that holds the flood back is then a weir of its own shape in the model, and no more gets through than fits.", sure=0.85)


@way("weir_by_2d")
def _(f, d):
    yield from d.to("over_roads", "each", "HEC-RAS then takes the weir formula where the water falls over a road, and the 2D equations where the flood drowns it, as HEC advises.", sure=0.9)
    yield from d.to("drowned_pct", 85, "Fewer roads then count as drowned, and HEC-RAS takes the weir formula over the others.", sure=0.6)


@way("starts_late")
def _(f, d):
    yield from d.to("sdf_start_hr", None, "The storm's own water then fills the valley and the ponds above the roads. The run takes longer by the hours that it begins earlier.", sure=0.9, more={"sdf_hours": None})


@way("starts_full")
def _(f, d):
    yield from d.to("sdf_start_hr", None, "The run then begins before the dam lets more through than the river carries every day, and the storm's own water fills the ponds. It takes longer by the hours that it begins earlier.", sure=0.9,
                    more={"sdf_hours": None})


@way("output_coarse")
def _(f, d):
    want = max([m for m in (1, 2, 5, 10, 15, 30) if m * 60 <= f.numbers.get("expected", math.nan) * 1.0001], default=1)
    yield from d.to("mapping_min", want, "The hydrograph and the maps then hold the peak. The result files get larger; the flood stays the same.", sure=0.9)


@way("breach_never")
def _(f, d):
    top, key = f.numbers.get("expected", math.nan), f"{f.run}_trigger_ft"
    if f.run == "sunny_day":
        yield from d.to("sunny_inflow_cfs", None, "Then as much water comes in as the spillway lets out, and the lake stays at its level until the dam fails.", sure=0.93)
    yield from d.to(key, None, "The dam then fails just under the highest pool of the flood.", sure=0.9)
    if top == top:
        yield from d.to(key, round(top - d.datum - 0.05, 2), "The dam then fails when the pool in HEC-RAS peaks.", sure=0.85)


@way("breach_early")
def _(f, d):
    want, key = f.numbers.get("expected", math.nan), f"{f.run}_trigger_ft"
    yield from d.to(key, None, "The dam then fails at the peak of the flood, which gives the largest flood below it.", sure=0.9)
    if want == want:
        yield from d.to(key, round(want - d.datum - 0.1, 2), "The dam then fails at the peak of the flood, which gives the largest flood below it.", sure=0.8)


@way("outlet_steep", "outlet_flat")
def _(f, d):
    yield from d.to("outlet_slope", None, "The water then leaves the model at the river's own slope. Only the last stretch of the model changes.", sure=0.9)
    want = f.numbers.get("expected", math.nan)
    if want == want:
        yield from d.to("outlet_slope", float(f"{want:.2g}"), "The water then leaves the model at the river's own slope. Only the last stretch of the model changes.", sure=0.7)


@way("river_too_short")
def _(f, d):
    now, v, o = d.number("length_mi"), d.var("length_mi"), d.end and d.end.offer
    if now != now:
        return
    down = "The maps then follow the flood further down, to where the failure adds little. The run takes longer."
    if o and o.look_mi:  # before the way back to OpenEAP's own length (_own), which knows nothing of the flood
        yield Fix(f"Look further down the river, then model it down to mile {o.to_mi:g}", {"run": {"to_mile": o.to_mi}}, f"OpenEAP has looked {d.end.seen_mi:.3g} miles down the river so far. It looks {o.look_mi:g} miles down first, "
                  f"which brings the roads, homes and side streams there into the plan. {down}", kind="geometry", sure=0.95)
    else:
        to = o.to_mi if o else min(round(1.5 * now + 1, 1), v.high)
        yield from d.to("length_mi", None if abs(to - float(v.suggested)) < 0.05 else to, f"The model then ends {o.until}. The run takes longer." if o and o.until else down, sure=0.95 if o else 0.85)
    yield from d.to("length_mi", None, "The maps then follow the flood as far as research looked.", sure=0.7)
    if not o and now >= v.high:
        yield Fix("Look further down the river, then model more of it", {}, "", by_hand=f"The model goes {now:g} miles down the river. {v.beyond}.", kind="by hand", sure=0.7)


@way("pilot_high")
def _(f, d):
    want = f.numbers.get("expected", math.nan)
    yield from d.to("pilot_cfs", None, "The river then carries no more before the flood than the solver needs.", sure=0.85)
    if want == want:
        yield from d.to("pilot_cfs", float(f"{want:.2g}"), "The river then carries about 1% of the peak before the flood, as HEC advises.", sure=0.7)


@way("breach_coef")
def _(f, d):
    yield from d.to(f"{f.run}_weir_coef", None if d.made_here else 2.6, "HEC's value for such a dam. The flow through the breach follows this number one for one.", sure=0.9)


@way("breach_no_bottom")
def _(f, d):
    yield from d.to(f"{f.run}_bottom_width_ft", None, "The breach then follows the formula, with a bottom of at least a third of its average width.", sure=0.85, more={f"{f.run}_side_slope": None})
    has, wide = d.number(f"{f.run}_bottom_width_ft"), 2 * f.numbers.get("expected", math.nan)
    if wide == wide and has == has:
        slope = d.number(f"{f.run}_side_slope")
        depth = (wide - has) / slope if slope > 0 else math.nan
        if depth > 0:
            yield from d.to(f"{f.run}_bottom_width_ft", round(wide / 2, 1), "The average width stays the same, with a bottom of half of it and steeper sides.", sure=0.8, more={f"{f.run}_side_slope": round(wide / 2 / depth, 2)})


@way("breach_wide", "breach_narrow", "breach_negative")
def _(f, d):
    yield from d.to(f"{f.run}_bottom_width_ft", None, "The width is then the one that OpenEAP works out for this dam. A wider breach gives a higher peak.", sure=0.85, more={f"{f.run}_side_slope": None})


@way("breach_fast", "breach_slow")
def _(f, d):
    yield from d.to(f"{f.run}_formation_hr", None, "The time is then the one that OpenEAP works out for this dam. A faster breach gives a higher peak.", sure=0.85)


@way("n_low", "n_high", "n_slip")
def _(f, d):
    yield from d.to("n_by", "cover", "Every cell or section then takes the n of its own land cover, and the stream channel has its own.", sure=0.8)
    if d.value("n_by") == "one" or d.value("method") == "1d":
        want = f.numbers.get("expected", math.nan)
        if want == want:
            yield from d.to("manning_n", round(want, 3), "The value that the land cover of this valley gives. A higher n makes the water deeper and slower.", sure=0.7)


@way("n_default", "n_swapped")
def _(f, d):
    yield from d.to("n_by", "cover", "Every cell or section then takes the n of its own land cover, and the stream channel has its own.", sure=0.85)


@way("dam_coef")
def _(f, d):
    yield from d.to("dam.crest_coefficient", None, "HEC-HMS and HEC-RAS then pass the flood over the dam as a broad earthen crest does.", sure=0.9)


@way("ras_too_long")
def _(f, d):
    now = d.number("cell_ft")
    if d.value("method") == "2d" and now == now:
        up = min([c for c in RS.CELLS if c > now * 1.3], default=None)
        if up:
            yield from d.to("cell_ft", up, f"About {(up / now) ** 2:.1f} times fewer cells, so a much quicker run. The map shows less.", sure=0.6, more={"step_s": None})
        yield from d.to("method", "1d", "Minutes instead of hours, for a valley that is narrow enough for 1D.", sure=0.5)
    if d.number("length_mi") > 2:
        yield from d.to("length_mi", round(d.number("length_mi") / 2, 1), "Half the river. People further down are then not on the maps.", sure=0.3)


@way("ras_stuck")
def _(f, d):
    yield from d.to("breach.bottom_elev_ft", None, "The breach then stops at the streambed of the project.", sure=0.7)
    yield from d.to("adjust_step", False, "HEC-RAS then keeps one interval, and says where it goes wrong instead of standing still.", sure=0.55, more={"step_s": _step(d, d.number("step_s") / 2)})


@way("ras_output_fine")
def _(f, d):
    out = d.number("mapping_min") * 60
    if out == out and d.number("step_s") > out:
        yield from d.to("step_s", _step(d, out), "The computation interval has to be shorter than the interval of the output.", sure=0.9)
    yield from d.to("mapping_min", None, "Results are then written every few minutes, longer than one step.", sure=0.8)


@way("ras_mesh_refused")
def _(f, d):
    now = d.number("cell_ft")
    if now == now:
        yield from d.to("cell_ft", round(now * 1.1), "A slightly different grid falls differently along the banks and the edge. The flood hardly changes.", sure=0.7)
    yield from d.to("bank_faces", False, "The mesh is then a plain grid. Water can run through road banks that no cell face lies on.", sure=0.5)


@way("ras_dam_low")
def _(f, d):
    now = d.number("toe_ft")
    if now == now:
        yield from d.to("toe_ft", round(1.5 * now + 20, -1), "The mesh then starts further from the dam, where the ground is lower.", sure=0.7)


@way("ground_high")
def _(f, d):
    high, above = f.numbers.get("height", math.nan), f.numbers.get("above", math.nan)
    if above > 0:
        yield from d.to("breach.bottom_elev_ft", round(f.numbers["has"] - d.datum, 1), f"The breach is then worked out for {above:.0f} ft instead of {high:.0f} ft. It takes about {high / above:.1f} times as long to open, "
                        "so the peak comes out lower. Right when the height on paper counts a part below the ground, such as a cutoff trench.", sure=0.4)


@way("ras_terrain_short")
def _(f, d):
    yield from d.to("terrain_file", "none", "The ground then comes from the national lidar, which covers the whole model.", sure=0.8)
    now = d.number("margin_ft")
    if now > 300:
        yield from d.to("margin_ft", round(now / 2, -2), "The model then stays inside the ground that is known. Look whether the flood still fits.", sure=0.5)


@way("ras_flow_short")
def _(f, d):
    yield from d.to("sdf_hours", None, "The run is then as long as the flood that HEC-HMS gives.", sure=0.7)
    yield from d.to("sdf_start_hr", None, "The run then starts where the flood does.", sure=0.6)


@way("ras_breach_off_dam")
def _(f, d):
    for sid in ("sdf", "sunny_day"):
        yield from d.to(f"{sid}_bottom_width_ft", None, "The breach then follows the formula and fits on the dam.", sure=0.7, more={f"{sid}_side_slope": None})


@way("hms_step_long")
def _(f, d):
    now = d.number("timestep_min", "hms")
    v = d.var("hydrology.timestep_min", "hms") or d.var("timestep_min", "hms")
    if v is not None:
        now = float(v.value)
        want = max([m for m in ST.HMS_STEPS if m < now], default=None)
        if want:
            yield from d.to(v.key, want, "A shorter step catches the peak of a quick watershed. The flood comes out a little higher and sooner.", "hms", 0.8)


@way("hms_run_short")
def _(f, d):
    now = d.number("duration_hr", "hms")
    if now == now:
        yield from d.to("duration_hr", 12 * math.ceil(1.5 * now / 12), "The whole flood is then in the run. The peak stays as it is when it was in before.", "hms", 0.85)


@way("hms_step_rough")
def _(f, d):
    now, points = d.number("hydrology.timestep_min", "hms"), f.numbers.get("has", math.nan)
    if now == now and points == points:
        rise = points * now  # minutes; it holds half a step itself
        want = max([m for m in ST.HMS_STEPS if m < now and (rise - now / 2 + m / 2) / m >= 5], default=ST.HMS_STEPS[0])
        yield from d.to("hydrology.timestep_min", want, "The peak of the flood is then drawn sharp. It comes out a little higher.", "hms", 0.85)


@way("hms_base_flow")
def _(f, d):
    yield from d.to("hydrology.baseflow_cfs", 0, "Beside a design flood the base flow does not matter.", "hms", 0.8)


@way("hms_area_odd")
def _(f, d):
    yield from d.to("dam.drainage_area_sqmi", _three(f.numbers.get("expected")), "That is the area on the map of the river network. The volume and the peak of the flood go with it.", "hms", 0.75)


@way("hms_lag_odd", "hms_no_transform")
def _(f, d):
    want, tc, r = f.numbers.get("expected", math.nan), d.number("clark_tc_hr", "hms"), d.number("clark_r_hr", "hms")
    why = "That is what the length and the slope of this watershed give. A shorter lag makes the peak higher, a longer one makes it lower."
    if tc == tc and d.value("transform_method", "hms") == "clark":
        yield from d.to("clark_tc_hr", _three(want / 0.6), why, "hms", 0.7, more={"clark_r_hr": _three(r * want / 0.6 / tc)} if r == r and tc > 0 else None)
    elif d.value("transform_method", "hms") == "snyder":
        yield from d.to("snyder_tp_hr", _three(want), why, "hms", 0.7)
    else:
        yield from d.to("hydrology.lag_hr", _three(want), why, "hms", 0.7)


@way("hms_prf_odd")
def _(f, d):
    yield from d.to("hydrology.peak_rate_factor", 484, "The usual value. The peak comes out higher, and the volume stays the same.", "hms", 0.75)


@way("hms_losses_high", "hms_losses_low")
def _(f, d):
    yield from d.to("hydrology.curve_number", _three(f.numbers.get("curve number")), "That is the curve number of the soils and the land cover of this watershed.", "hms", 0.75)


@way("hms_start_low", "hms_start_high")
def _(f, d):
    yield from d.to("hydrology.starting_pool", "normal", "The reservoir then stands at normal pool when the storm comes, as rules for design floods ask.", "hms", 0.85)


def _three(v: Optional[float]) -> Optional[float]:
    """The number with three digits, or None when there is none."""
    return float(f"{v:.3g}") if v is not None and math.isfinite(v) else None


# ------------------------------------------------------------------ put together


def _own(f: Finding, d: Desk) -> Iterator[Fix]:
    """Back to the suggestion, for every value behind this problem that the user has changed."""
    other = {"sdf": "sunny_", "sunny_day": "sdf_", "sdf_no_breach": "sunny_"}.get(f.run)
    for program, keys in f.problem.keys.items():
        for key in keys:
            v = d.var(key, program)
            if v is not None and v.changed and not v.ask and not (other and key.startswith(other)) and not (f.numbers.get("least") and key.endswith("cell_ft")):  # no other size of the cells helps there
                yield from d.to(key, None, f"You changed this value. OpenEAP's reason for its own: {v.why}", program, 0.9)


def ways(f: Finding, d: Desk) -> list[Fix]:
    """The ways out, the best first."""
    out: list[Fix] = []
    if d.sheets:
        special = list(WAYS[f.id](f, d)) if f.id in WAYS else []
        for x in (*(x for x in _own(f, d) if not any(_within(x, y) and x.changes != y.changes for y in special)), *special):  # what belongs together goes back together: the breach's width and its side slopes
            if not any(x.changes == y.changes or _within(x, y) for y in out):
                out.append(x)
    out = _learned(f, d, out)
    out.sort(key=lambda x: -x.sure)
    if not out and f.severity != "note":
        texts = list(f.problem.fix) or ["Look at the model at the place named here."]
        out.append(Fix(texts[0], {}, "", by_hand=" ".join(texts), kind="by hand", sure=0.5))
        if d.made_here and f.problem.of == "ras" and not f.problem.loud and f.severity == "wrong":
            out.append(Fix(AGAIN, {"run": {"write": True}}, "OpenEAP sets this value itself, and right. If somebody changed the model in HEC-RAS since, that model goes into a folder of its own.", kind="numerics", sure=0.6))
    return out[:4]


def _learned(f: Finding, d: Desk, out: list[Fix]) -> list[Fix]:
    """The ways out after those that were tried before: what is still wrong now was not cured by them. One that did not help is not offered again, nor more of the same; the next way
    takes it back, because it only costs time or changes the answer for nothing."""
    for r in d.log:
        if r.get("did") != "changed" or r.get("problem") != f.id or not r.get("after"):
            continue
        for c in r.get("changes") or []:
            v = d.var(c.get("key", ""), c.get("program", ""))
            if v is None or "now" not in c or not ST.same(v.value, c["now"]):
                continue  # it has been changed again since
            then, has, right = (r.get("numbers") or {}).get("has"), f.numbers.get("has"), f.numbers.get("expected")
            known = all(isinstance(x, (int, float)) and math.isfinite(x) for x in (then, has, right))
            off = abs(has - right) / max(abs(then - right), 1e-9) if known else 1.0
            helped = off < 0.7
            f.evidence.append(f"Tried before: {c['label']} from {c['from']} to {c['to']}{' ' + c['units'] if c.get('units') else ''}. That " + (
                "helped, but not enough" if helped else "made it worse" if off > 1.3 else "did not help") + (f" ({then:.3g} before, {has:.3g} after, where about {right:.3g} would be right)." if known else "."))
            back = None if ST.same(c["was"], v.suggested) else c["was"]
            keep = []
            for x in out:
                to = x.changes.get(c["program"], {}).get(c["key"], "none")
                if to != "none" and (to is None or ST.same(to, c["was"])):
                    continue  # that is where it came from
                if to != "none" and not helped and _further(c["was"], c["now"], to):
                    x.sure *= 0.3
                elif to == "none" and not helped and x.changes and x.kind != "by hand":
                    x.changes = {**x.changes, c["program"]: {**x.changes.get(c["program"], {}), c["key"]: back}}
                    x.label += f"; and {v.label[:1].lower() + v.label[1:]} back to {c['from']}"
                keep.append(x)
            out = keep
    return out


def _further(was: Any, now: Any, to: Any) -> bool:
    """Whether a value goes on in the direction from `was` to `now`."""
    try:
        return (float(now) - float(was)) * (float(to) - float(now)) > 0
    except (TypeError, ValueError):
        return False


def _within(a: Fix, b: Fix) -> bool:
    """Whether b already does all that a does."""
    return all(k in b.changes.get(p, {}) and b.changes[p][k] == x for p, c in a.changes.items() for k, x in c.items())


def question(f: Finding, d: Desk) -> Optional[Question]:
    """What to ask the user about it. None when nothing hangs on the answer."""
    if f.id == "ground_high" and f.fixes:  # two sources that differ: nothing says that the model is wrong
        high, above = f.numbers["height"], f.numbers["above"]
        return Question(f.id, "Which height is right for the breach, the one on paper or the one above the ground?", [
            Option(f"The height above the ground, {above:.0f} ft", f.fixes[0].effect, f.fixes[0].changes),
            Option(f"The height on paper, {high:.0f} ft", "Right when the lidar sees only the water or the mud below the dam. The breach opens faster and the peak comes out higher, which is the safe side.", {})], 1,
            "The lidar can't see below water. A drawing of the dam or a look at its foot settles it.")
    if f.severity == "note":
        return None
    can = [x for x in f.fixes if x.changes]
    if not can:
        return None
    options = [Option(x.label, x.effect, x.changes) for x in can]
    if f.severity != "stops":
        options.append(Option(KEEP, "The results stay as they are, and the report says why you keep them.", {}))
    text = "HEC cannot go on like this. What should OpenEAP change?" if f.severity == "stops" else "Which run should the plan rest on?" if f.id == "changed_by_hand" else \
        "Should OpenEAP change this and run it again, or is it right for this dam?"
    if f.id == "cells_coarse" and f.numbers.get("least"):  # one small flood is no reason to change all three
        return Question(f.id, text, options, len(options) - 1, "So small a flood reaches only what stands right beside the stream.")
    return Question(f.id, text, options, 0, f.fixes[0].effect)


def with_fixes(found: list[Finding], d: Desk) -> list[Finding]:
    for f in found:
        f.fixes = ways(f, d)
        f.question = f.question or question(f, d)
    return found
