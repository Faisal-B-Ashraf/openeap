"""The text files of a 1D HEC-RAS model (ras1d.py): geometry and unsteady flows. The plan, project and map files are the same as for the
2D model (ras_files.py). The record layouts follow the text files HEC-RAS writes for a river reach with cross sections and an inline
structure (HEC-RAS User's Manual, geometric data and unsteady flow data)."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np

from . import road_files
from .falls import Weir, weir
from .ras1d import MAX_HTAB, REACH, RIVER, Scene1D, Section
from .ras_files import DSS, POOL, Plan, _name, fit, pairs, ras_interval, table, way_out
from .still import MAX_BLOCKS, join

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
        out += _section(x, sc, when)
        if id(x) in after:
            out += road_files.node(after[id(x)], look)
        elif falls and x.rs in falls:
            out += weir(x, y, falls[x.rs].over_ft)
    out += [f"Storage Area={_name(POOL)},{qx:.4f},{qy:.4f}", f"Storage Area Surface Line= {len(Q)} ", *(fit(x, 16) + fit(y, 16) + " " * 16 for x, y in Q),
            "Storage Area Type= 1 ", "Storage Area Area=", "Storage Area Min Elev=", f"Storage Area Vol Elev= {len(sc.elev_volume)} ", *pairs(sc.elev_volume, 5, 8),
            "Storage Area Is2D=0", "Storage Area Point Generation Data=,,,", "Storage Area 2D Points= 0 ", "Storage Area 2D PointsPerimeterTime=",
            "Storage Area Mannings=0.06", "", "LCMann Time=Dec/30/1899 00:00:00", "LCMann Region Time=Dec/30/1899 00:00:00", "LCMann Table=0", "Chan Stop Cuts=-1 ", "", "", "",
            "Use User Specified Reach Order=0", "GIS Ratio Cuts To Invert=-1", "GIS Limit At Bridges=0", "Composite Channel Slope=5"]
    return "\n".join(out) + "\n"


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
    out += [_location(down[-1]), *way_out(sc.outlet_slope, sc.outlet_level, pl.hours)]
    dt, h = pl.pool_inflow
    out += [_location(area=POOL), f"Interval={ras_interval(dt)}", f"Lateral Inflow Hydrograph= {len(h)} ", *table(np.asarray(h, float)), *DSS]
    return "\n".join(out) + "\n"


__all__ = ["first_flows", "flow", "geometry"]
