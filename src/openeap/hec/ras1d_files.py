"""The text files of a 1D HEC-RAS model (ras1d.py): geometry and unsteady flows. The plan, project and map files are the same as for the
2D model (ras_files.py). The record layouts follow the text files HEC-RAS writes for a river reach with cross sections and an inline
structure (HEC-RAS User's Manual, geometric data and unsteady flow data)."""

from __future__ import annotations

import itertools
from datetime import datetime
from typing import Optional

import numpy as np

from . import road_files
from .falls import Weir, weir
from .ras1d import MAX_HTAB, REACH, RIVER, Scene1D, Section
from .ras_files import DSS, POOL, Plan, _name, fit, pairs, ras_interval, table, way_out
from .still import MAX_BLOCKS, join

GATE = "OpenEAP gate="  # a line that stands beside a structure of FEMA's model: gate, feet open, number of openings
HEADWATER = "Lateral Weir HW RS Station="
BY_HAND = "Lateral Weir HW RS User Defined="  # -1: HEC-RAS takes those stations and doesn't work them out by itself
TAILWATER = "Lateral Weir End="  # where the water over a bank goes. their_model.read leaves the river station behind it, or nothing where it goes out of the reach
UNDER_ROAD_FT = 1.0  # how far the ground of the strip under a road's crest stands below it


def _head(kind: int, rs: str, lengths=None) -> str:
    return f"Type RM Length L Ch R = {kind} ,{_name(rs, 8)}," + (",".join(f"{x:g}" for x in lengths) if lengths is not None else ",,")


def _section(x: Section, sc: Scene1D, when: str) -> list[str]:
    bed = float(x.z[(x.sta >= x.banks[0]) & (x.sta <= x.banks[1])].min())  # HEC-RAS wants the table to start in the channel, also with lower ground beside it
    step = max(sc.htab_ft, (float(max(x.z[0], x.z[-1], bed + 10.0)) - bed) / (MAX_HTAB - 2))
    count = int(min(np.ceil((float(x.z.max()) - bed) / step) + 2, MAX_HTAB))
    sta, z, still, lasts = x.sta, x.z, list(x.ineffective), ["T" if x.lasts else "F"] * len(x.ineffective)
    # Past the end stand strips with ground from low to high: just under the part of a road's crest that has no room in the section, and that of the side valleys. The side valleys' only holds water, up to a
    # wall that the flood never passes, or the strip would carry flow. The other one does so up to the road and no higher: over ineffective ground HEC-RAS counts a road only above that ground's level.
    strips = [q for q in (None if x.crest is None else (x.crest - [0.0, UNDER_ROAD_FT], float(x.crest[0, 1])), None if x.side is None else (x.side, None)) if q]
    if len(still) + len(strips) > MAX_BLOCKS + 1:
        still = join(still, MAX_BLOCKS + 1 - len(strips))
        lasts = lasts[:len(still)]
    wall = max(float(z[-1]), *(float(q[-1, 1]) for q, _ in strips), 0.0) + 60.0 if strips else 0.0
    for q, level in strips:
        end = float(sta[-1])
        sta, z = np.r_[sta, end + 0.5, end + 1.0 + q[:, 0]], np.r_[z, z[-1], q[:, 1]]
        if q is strips[-1][0]:
            sta, z = np.r_[sta, sta[-1] + 1.0], np.r_[z, wall]
        still.append((end, round(float(sta[-1]), 1), wall if level is None else level))
        lasts.append("T")
    out = [_head(1, x.rs, x.lengths), f"XS GIS Cut Line={len(x.line)}", *pairs(x.line, 2, 16), f"Node Last Edited Time={when}",
           f"#Sta/Elev= {len(sta)} ", *pairs(zip(sta, z), 5, 8), f"#Mann= {len(x.n)} ,-1 , 0 ", *table([v for a, n in x.n for v in (a, n, 0)], 9)]
    if still:
        # Permanent ones (T) carry flow only with the water above that level, but their whole width rubs at once, and with one hydraulic radius for the overbank (still.py) the flood got slower
        # there while it rose: 1.7 ft too high at the lower end of a valley in Pennsylvania. The others (F) carry flow with all of their depth above it, which switches on at once. Beside a road
        # the pond stands at about that level for hours, and in Illinois the flow above a blocked road jumped to twice the flood again and again. There friction hardly matters, so they are permanent.
        # The same close behind a road: in Pennsylvania a hollow of 212 by 20 ft switched on there, the flow area grew by two thirds at once, and 244 steps did not settle.
        # And right below the dam: in Tennessee a flat of 350 ft behind a low ridge switched off when the falling flood passed that level, and no solver and no step got over it.
        out += [f"#XS Ineff= {len(still)} ,-1 ", *table([v for q in still for v in q], 9), "Permanent Ineff=", "".join(f.rjust(8) for f in lasts)]
    return out + [f"Bank Sta={x.banks[0]:g},{x.banks[1]:g}", "XS Rating Curve= 0 ,0", f"XS HTab Starting El and Incr={bed + 0.1:.2f},{step:.2f}, {count} ",
                  *([f"Exp/Cntr(USF)={x.loss[0]:g},{x.loss[1]:g}"] if x.loss else []), "Exp/Cntr=0.3,0.1", ""]


def their_gates(sc: Scene1D) -> list[tuple[str, str, float, float]]:
    """(river station, name, feet open, number of openings) of the gates in FEMA's model. They stand as in its 100-year flood."""
    out = []
    for x in sc.valley:
        if x.theirs is not None:
            for b, rs in zip(x.theirs.after, structures(x)):
                out += [(rs, q[0], float(q[1]), float(q[2])) for y in b if y.startswith(GATE) for q in [y[len(GATE):].rsplit(",", 2)]]
    return out


def structures(x: Section) -> list[str]:
    """The river stations of the structures of FEMA's model below a section: first those across the river, then those along its bank. A road of the list that stands there instead of FEMA's bridge has the first one."""
    return [f"{int(x.rs) - 1 - x.theirs.closed - i}" for i in range(len(x.theirs.after) + len(x.theirs.aside))]


def _now(sc) -> dict[str, str]:
    """The river station that each of the study's sections has in our model. The double of one, for a side stream, is not meant where the study names it."""
    return {x.theirs.rs: x.rs for x in sc.sections if x.theirs is not None and not x.theirs.again}


def _their_section(x: Section, sc: Scene1D, when: str, now: dict[str, str], look: bool = False, road: list[str] = (), below: Optional[Section] = None, weir: bool = False) -> list[str]:
    """A section of FEMA's own model with the structures below it, as they stand in its file (their_model.py). now: the study's river stations and those they have here. road: the lines of a road that stands there as the
    list of roads says (their_roads.py). below: the next section down the river. weir: OpenEAP has a weir right below it (falls.py, or the weir of a road)."""
    q = x.theirs if x.crest is None else x.theirs.with_strip(x.crest, UNDER_ROAD_FT)
    if weir and q.known is not None:
        from .their_model import beside_a_weir

        q = beside_a_weir(q)
    low = float(q.z.min())
    in_channel = q.z[(q.sta >= q.banks[0]) & (q.sta <= q.banks[1])]
    bed = float(in_channel.min()) if len(in_channel) else low
    top = max(float(min(x.theirs.z[0], x.theirs.z[-1])), bed + 10.0)
    step = max(sc.htab_ft, (top - bed) / (MAX_HTAB - 2))
    count = int(min(np.ceil((float(x.theirs.z.max()) - bed) / step) + 2, MAX_HTAB))
    told = next((i + 1 for i, y in enumerate(q.body) if y.startswith("END DESCRIPTION")), 0)
    sta, z = q.ground()
    loss = [y for y in q.body[told:] if y.startswith("Exp/Cntr")]
    in_flood = [y for y in loss if not (q.carried and y.startswith("Exp/Cntr(USF)"))]  # the study's own numbers for unsteady flow would count these losses a second time
    out = [_head(1, x.rs, x.lengths), *_told(q.body[:told], q), f"XS GIS Cut Line={len(q.line)}", *pairs(q.line, 2, 16), f"Node Last Edited Time={when}", f"#Sta/Elev= {len(sta)} ", *pairs(zip(sta, z), 5, 8),
           f"#Mann= {len(q.n)} ,-1 , 0 ", *table([v for a, n in q.n for v in (a, n, 0)], 9), *(y for y in q.body[told:] if y.strip() and y not in loss), f"XS HTab Starting El and Incr={bed + 0.1:.2f},{step:.2f}, {count} ", *(in_flood or ["Exp/Cntr=0.3,0.1"]), ""]
    if q.flat:  # HEC-RAS's tables for the roads take these numbers, the finite volume solver only those for unsteady flow
        out = ["Exp/Cntr=0,0" if y.startswith("Exp/Cntr=") else y for y in out]
    out += road
    for lines, rs in zip([*q.after, *q.aside] if any(x.lengths) else (), structures(x)):
        kind = lines[0].split("=")[1].split(",")[0].strip()
        at = lambda y: y if not y.startswith(HEADWATER) else f"{HEADWATER}{now[y[len(HEADWATER):].split(',')[0].strip()]},{y.split(',', 1)[1]}"  # noqa: E731
        if kind == "6":
            lines = _leads(lines, now)
        size = [*(road_files.look_table() if look else ()), f"BC HTab HWMax={x.table[0]:.1f}", f"BC HTab MaxFlow={x.table[1]:.0f}"] if x.table is not None and kind in ("2", "3", "4") else []
        lines = [y for y in lines[1:] if not y.startswith(GATE)]
        if own := next((g for g in (x.table or ())[2:] if g.rs == rs), None):
            i = next((i for i, y in enumerate(lines) if y.startswith("BC User HTab")), len(lines))
            lines, size = [*lines[:i], *itertools.dropwhile(lambda y: y.startswith(("BC User HTab", " ")) or not y.strip(), lines[i:])], [*size, *own.lines()]
        if kind == "3" and below is not None and below.theirs is not None:
            lines = _own_inside(_own_inside(lines, x.theirs, "U"), below.theirs)
        out += [_head(int(kind), rs), *map(at, lines), *size, ""]  # with their blank rows: a deck without a low chord
    return out


def _told(lines: list[str], q) -> list[str]:
    """The description of a section of the study's (these lines of its file, if it has one) with what OpenEAP has changed in it: HEC-RAS shows it beside the section, and whoever opens the model there sees why it is not the study's."""
    new = []
    if q.own_n is not None and (q.breach == 1.0 or q.n_by != (1.0, 1.0, 1.0)):
        new.append("OpenEAP: Manning's n is {:.2f}, {:.2f} and {:.2f} times the study's left of the channel, in it and right of it.".format(*q.n_by))
    if q.slot is not None:
        new.append(f"OpenEAP: the slot at station {q.slot[0]:g} is no ground. It keeps the level right above a steep fall of the bed.")
    if new:
        new.append("Both are for the 1D finite volume solver." if len(new) > 1 else "That is for the 1D finite volume solver.")
    if q.breach != 1.0:
        new.append(f"OpenEAP: Manning's n is raised to {q.breach:.2f} times its normal value here, so close to the dam. HEC's dam break guidance advises that for the turbulence, sediment and debris of a breach.")
    if q.flat:
        new.append("OpenEAP: the study's losses for water that narrows and widens are 0 here. In unsteady flow only HEC-RAS's table for the bridge beside this section takes them, and with them it was wrong.")
    if q.banked:
        new.append("OpenEAP: ground without flow carries only the water above its rim here. To HEC-RAS it is a part of the weir below, and as the study has it all of it counts at once when the water reaches the rim.")
    if not new:
        return lines
    return [*lines[:-1], *new, lines[-1]] if lines else ["BEGIN DESCRIPTION:", *new, "END DESCRIPTION:"]


def _own_inside(lines: list[str], q, side: str = "D") -> list[str]:
    """A bridge of the study's with its own cross section on the downstream side (D) or the upstream one (U), where the section beside it there (q) has another roughness than in the study (their_friction.py) or a slot (slots.py). HEC-RAS else takes
    that section for it, with that roughness.
    It is made for the open river: under a building 719 ft long below a dam in New York (NY00767) it took so much from the water that the river above stood 17 ft too high.
    The banks go in with all of their digits: HEC-RAS refuses a bridge whose bank is not one of its stations (8141.47 for 8141.471, below a dam in Iowa, IA01132)."""
    if q.own_n is None and q.slot is None or any(y.startswith(f"BR {side} #Sta") for y in lines):
        return lines
    n = q.n if q.own_n is None else q.own_n
    i = next((i for i, y in enumerate(lines) if y.startswith(("BC Design", "BR D #Sta"))), len(lines))  # the upstream side stands first
    return [*lines[:i], f"BR {side} #Sta/Elev= {len(q.sta)} ", *pairs(zip(q.sta, q.z), 5, 8), f"BR {side} #Mann= {len(n)} ", *pairs(n, 5, 8), f"BR {side} Banks=" + ",".join(fit(x, 8).strip() for x in q.banks), *lines[i:]]


def _leads(lines: list[str], now: dict[str, str]) -> list[str]:
    """A structure along the bank whose water comes back to a section that this model has, or leaves it for good. HEC-RAS refuses a section that is not there: two studies in Montana and Utah lead into a side channel."""
    to = next((now.get(y[len(TAILWATER):].strip()) for y in lines if y.startswith(TAILWATER)), None)
    out = []
    for y in lines:
        if y.startswith(TAILWATER):
            y = TAILWATER + ",".join((_name(RIVER if to else ""), _name(REACH if to else ""), _name(to or "", 8), " " * 16))
        elif y.startswith(TW := "Lateral Weir TW RS Station="):
            if to is None or (there := now.get(y[len(TW):].split(",")[0].strip())) is None:
                continue
            y = f"{TW}{there},{y.split(',', 1)[1]}"
        elif y.startswith("Lateral Weir TW Multiple XS") and to is None:
            y = "Lateral Weir TW Multiple XS=0"
        out.append(y)
    return out


def _close(line: np.ndarray, ground: np.ndarray) -> bool:
    """Whether a weir's line passes a point of its own or of the ground at almost, but not exactly, the ground's level."""
    s = np.unique(np.r_[line[:, 0], ground[:, 0]])
    s = s[(s >= max(line[0, 0], ground[0, 0])) & (s <= min(line[-1, 0], ground[-1, 0]))]
    z = np.interp(s, *ground.T)
    apart = np.abs(np.interp(s, *line.T) - z)
    return bool(((apart > 1e-9) & (apart < 4 * np.spacing(np.abs(z).astype("float32")))).any())


def clear_of_points(lines: list[str]) -> list[str]:
    """A geometry file whose weirs across the river stand a hundredth of a foot higher, or a few, where their line would pass a point of the ground of the section above at almost its level. HEC-RAS puts a point of its own where the
    two lines cross. It works that out in numbers of seven digits, and then the new point can fall on the old one: "The GUI sent the station/elevation points out of order", and it refuses the whole model. At an open road
    in West Virginia they came within 0.00005 ft of each other. HEC-RAS 6.6 refused that and 0.0001 ft, and took 0.0002 ft and more, and exactly the same level."""
    from .their_model import _numbers

    out, ground = list(lines), None
    for i, y in enumerate(lines):
        if y.startswith(("#Sta/Elev=", "#Inline Weir SE=")) and (n := int(y.split("=")[1].split()[0])) > 1:
            rows = lines[i + 1:i + 1 + -(-n // 5)]
            q = np.array(_numbers(rows, 8, 2 * n)).reshape(-1, 2)
            if y.startswith("#Sta"):
                ground = q
            elif ground is not None and np.isfinite(q).all() and _close(q, ground):
                up = next((k for k in range(1, 21) if not _close(np.round(q + [0.0, 0.01 * k], 4), ground)), 0)
                out[i + 1:i + 1 + len(rows)] = pairs(q + [0.0, 0.01 * up], 5, 8)
    return out


def geometry(sc: Scene1D, version: str, look: bool = False, falls: Optional[dict[str, Weir]] = None, title: str = "") -> str:
    """The .g01 file. look: for a first look at the highest water, with smaller tables for the roads. falls: weirs at steep falls of the ground, by the river station of the cross section right above each, see falls.py."""
    Q = np.vstack([sc.pool_polygon, sc.pool_polygon[:1]])
    R = sc.river_line
    allp = np.vstack([Q, R, *(x.line for x in sc.sections)])
    x0, y0, x1, y1 = allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()
    qx, qy = Q[:-1].mean(axis=0)
    m = R[len(R) // 2]
    when = f"{datetime.now():%b/%d/%Y %H:%M:%S}"
    out = [f"Geom Title={(title or sc.title)[:80]}", f"Program Version={version}", f"Viewing Rectangle= {x0:.2f} , {x1:.2f} , {y1:.2f} , {y0:.2f} ", "",
           f"River Reach={_name(RIVER)},{_name(REACH)}", f"Reach XY= {len(R)} ", *pairs(R, 2, 16), f"Rch Text X Y={m[0]:.2f},{m[1]:.2f}", "Reverse River Text= 0 ",
           f"Reach Upstream Storage Area={_name(POOL)}", ""]
    for x in sc.sections[:2]:
        out += _section(x, sc, when)
    out += [_head(5, sc.dam_rs), "Node Name=Dam", f"Node Last Edited Time={when}", f"IW Pilot Flow={sc.pilot_cfs:g}", f"#Inline Weir SE= {len(sc.dam_profile)} ",
            *pairs(sc.dam_profile, 5, 8), "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd",
            f"{sc.dam_dist_ft:g},{sc.dam_width_ft:g},{sc.dam_coef:g},0,0.95,, 0 ,,,,,", ""]
    after = {id(k.up): k for k in sc.nodes}
    for x, y in zip(sc.sections[2:], [*sc.sections[3:], None]):
        road = road_files.node(after[id(x)], look) if id(x) in after else []
        falling = not road and falls and x.rs in falls
        weirs = bool(falling or road and road[0].startswith("Type RM Length L Ch R = 5 "))
        out += _their_section(x, sc, when, _now(sc), look, road, y, weirs) if x.theirs is not None else [*_section(x, sc, when), *road]
        if falling:
            out += weir(x, y, falls[x.rs].over_ft)
    out += [f"Storage Area={_name(POOL)},{qx:.4f},{qy:.4f}", f"Storage Area Surface Line= {len(Q)} ", *(fit(x, 16) + fit(y, 16) + " " * 16 for x, y in Q),
            "Storage Area Type= 1 ", "Storage Area Area=", "Storage Area Min Elev=", f"Storage Area Vol Elev= {len(sc.elev_volume)} ", *pairs(sc.elev_volume, 5, 8),
            "Storage Area Is2D=0", "Storage Area Point Generation Data=,,,", "Storage Area 2D Points= 0 ", "Storage Area 2D PointsPerimeterTime=",
            "Storage Area Mannings=0.06", "", "LCMann Time=Dec/30/1899 00:00:00", "LCMann Region Time=Dec/30/1899 00:00:00", "LCMann Table=0", "Chan Stop Cuts=-1 ", "", "", "",
            "Use User Specified Reach Order=0", "GIS Ratio Cuts To Invert=-1", "GIS Limit At Bridges=0", "Composite Channel Slope=5"]
    return "\n".join(clear_of_points(out)) + "\n"


def _location(rs: str = "", area: str = "") -> str:
    return (f"Boundary Location={_name(RIVER if rs else '')},{_name(REACH if rs else '')},{_name(rs, 8)},{'':8},{'':16},{_name(area)},{'':16},{'':32}")


def first_flows(sc: Scene1D, pl: Plan) -> list[float]:
    """The flow at each section when the run starts: what the dam lets through, and each side stream from the section below the one it enters at."""
    q, out = max(pl.start_flow_cfs, sc.pilot_cfs), []
    for x in sc.sections:
        out.append(q)
        if x.rs in pl.side_inflows:
            q += float(pl.side_inflows[x.rs][1][0])
    return out


def flow(sc: Scene1D, pl: Plan, version: str) -> str:
    out = [f"Flow Title={pl.title[:80]}", f"Program Version={version}", "Use Restart= 0 "]
    down, q = [x.rs for x in sc.sections], first_flows(sc, pl)
    out += [f"Initial Flow Loc={_name(RIVER)},{_name(REACH)},{_name(rs, 8)},{q[i]:g}" for i, rs in enumerate(down) if i == 0 or q[i] != q[i - 1]]
    out += [f"Initial Storage Elev={_name(POOL)},{pl.pool_start_elev:.2f}",
            f"Initial RRR Elev={_name(RIVER)},{_name(REACH)},{_name(sc.sections[1].rs, 8)},{pl.pool_start_elev:.2f}",
            *(f"Initial RRR Elev={_name(RIVER)},{_name(REACH)},{_name(k.up.rs, 8)},{max(k.up.bed, k.down.bed) + k.stands:.2f}" for k in sc.nodes if k.weir)]
    for rs in down[2:]:
        if rs in pl.side_inflows:
            dt, h = pl.side_inflows[rs]
            out += [_location(rs), f"Interval={ras_interval(dt)}", f"Lateral Inflow Hydrograph= {len(h)} ", *table(h), *DSS]
    for k in sc.nodes:
        if k.way.parts.get("kind") == "gate":
            out += road_files.gate_flow(_location(k.rs), k.way, pl.hours)
    for rs in dict.fromkeys(g[0] for g in their_gates(sc)):
        out += [_location(rs), *(y for g in their_gates(sc) if g[0] == rs for y in road_files.gate_still(g[1], g[2] if g[3] > 0 else 0.0, pl.hours))]
    out += [_location(down[-1]), *way_out(sc.outlet_slope, sc.outlet_level, pl.hours)]
    dt, h = pl.pool_inflow
    out += [_location(area=POOL), f"Interval={ras_interval(dt)}", f"Lateral Inflow Hydrograph= {len(h)} ", *table(np.asarray(h, float)), *DSS]
    return "\n".join(out) + "\n"


__all__ = ["first_flows", "flow", "geometry", "structures"]
