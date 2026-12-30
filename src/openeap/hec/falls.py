"""Steep falls of the ground in a 1D model: an old dam that still stands in the lidar, a waterfall, the foot of a spillway.

HEC-RAS 6.6's 1D finite volume solver holds the water above such a place too high while the flow runs freely over it, and says nothing about it. In a made-up channel, 200 ft wide with a drop of 20 ft, it
stood 1.8 to 2.8 ft higher than critical flow needs, from 300 to 12,000 cfs. In unaltered models of 65 dams it was more than 1 ft at 42 places below 18 of them. A lake below a dam in New Jersey runs over its
whole dam all the time: a flood of 2,970 cfs came to it there, and 152 cfs went on. Closer cross sections above the drop change nothing. With a weir across the river, shaped like the ground itself, the level in
the channel was right to within 0.2 ft.

Where a flood covers the whole fall, the weir would be wrong: it stopped 60,000 cfs in the same channel, and they stood 5 ft too high. So every flood has its own geometry file, with weirs only at the falls that it
runs over freely, and only where its own run has shown the error.

The crest can not be as low as the ground: the solver then breaks off before its first step, without a word about the place. How high it has to stand came out of 25 trials in a channel of 12 to 200 ft: 0.2 to 0.4 ft
where the bed falls by up to 2 ft from the cross section before it, and up to 1.5 ft where that is 6 ft. Neither the time step nor a longer start changes that. So a run that breaks off gets higher ones.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..plain import in_a_row, take_away
from . import ras_files, ras_read
from .ras_files import _name, pairs
from .road_files import simple
from .road_tables import HELD_FT, section, settled

STEEP_FT, STEEP = 4.0, 0.015  # a fall: so much from one cross section to the next one, and so much per foot of the way
FREE, COVERED = 0.5, 0.75  # the water below a fall stands so high over its edge, as a share of the water above it: up to there it runs freely, and from there on a weir would hold it back
ROUNDS = 4  # a flood that gets past one fall can come to the next one
COEF = 3.0  # of the weir: critical flow over an edge has 3.09
OVER_FT, OVER = 0.4, 0.25  # its crest stands so high over the ground of the section above it, or at this share of what the bed falls from the section before that one, whichever is more
HIGHER, TRIES = 2.0, 3  # when HEC-RAS breaks off, the crests are so many times as high the next time, at most so often
SPARE_FT = 0.5  # a weir has to bring the water down by at least so much
DIST_FT, WIDE_FT = 5.0, 10.0  # it stands so far below the section above it, and is so wide


@dataclass
class Fall:
    """What a flood did at one."""
    rs: str  # river station of the cross section right above it
    s: float  # feet below the dam, or below the model's first cross section
    drop_ft: float
    high_ft: float  # how much higher the water stood above it than any flow of this flood needs
    covered: float  # the water below it over its edge, as a share of the water above it. Under 0 where it stands lower than the edge
    i: int = -1  # the number of that cross section in the file


@dataclass
class Weir:
    """One that a flood's own geometry has."""
    high_ft: float  # how much too high the water stood there without it
    over_ft: float  # its crest over the ground
    stands: bool = False  # a run went through with it
    held: bool = False  # another flood of this model got through with one there that is as high


def steep(sc) -> list[int]:
    """The numbers of the valley's cross sections right above a steep fall. Not beside a road or another dam, which have their own structure, not beside a bridge or weir of FEMA's own model, and not right below the dam. HEC-RAS
    draws a structure halfway between two cross sections. With two structures between the same two it shows a window ("Error determining interpolated cut line") and waits there."""
    from .their_model import bridges

    v, at = sc.valley, {id(x): i for i, x in enumerate(sc.valley)}
    taken = {at[id(k.up)] + d for k in [*sc.nodes, *bridges(sc)] for d in (-1, 0, 1)}
    return [i for i in range(1, len(v) - 2) if i not in taken and v[i].bed - v[i + 1].bed >= max(STEEP_FT, STEEP * v[i].lengths[1])]


def places(f, ft: float = 1.0) -> list[int]:
    """The same in the open result file of anybody's 1D model with one reach. ft: feet in the model's unit."""
    g, there = f.get(ras_read.SECTIONS), ras_read.built(f)
    if there is None or "Station Elevation Values" not in g:
        return []
    z, bed = g["Station Elevation Values"][()][:, 1], np.zeros(len(g["Attributes"]))
    for i, (a, n) in enumerate(g["Station Elevation Info"][()][:, :2]):
        bed[i] = z[a:a + n].min() * ft
    way, taken = np.nan_to_num(g["Attributes"]["Len Channel"].astype(float)) * ft, {i + d for _, i in there for d in (-1, 0, 1)}
    return [i for i in range(1, len(bed) - 2) if i not in taken and bed[i] - bed[i + 1] >= max(STEEP_FT, STEEP * way[i])]


def measured(f, at: Iterable[int], ft: float = 1.0) -> list[Fall]:
    """The falls below these cross sections of a finished 1D run, in the order of the file, each at its highest water. f: its open result file, ft: feet in the model's unit. Empty for a run without the cells of the
    finite volume solver. The highest water is held against the largest flow as well as against the flow of its own moment. Down a canyon in Colorado the flow jumped between 3,000 and 190,000 cfs from one minute to the
    next, and by one such minute the water stood 27 ft too high, where the flood needed all of it. In Rhode Island it stood highest at half of the peak flow."""
    from .ras1d import low_water

    at, cells = sorted(at), ras_read.above_each(f)
    if not at or cells is None:
        return []
    rows = f[f"{ras_read.SECTIONS}/Attributes"][()]
    below_first = np.r_[0.0, np.cumsum(np.nan_to_num(rows["Len Channel"].astype(float))[:-1])] * ft
    flow, level = (f[f"{ras_read.SERIES}/Cross Sections/{k}"][()].astype(float) for k in ("Flow", "Water Surface"))
    out = []
    for i in at:
        a, x, y = (section(f, j, ft) for j in (i - 1, i, i + 1))
        if x.bed - y.bed < max(STEEP_FT, STEEP * x.lengths[1]):  # a pit beside the flow made it look like one
            continue
        high, q = cells[:, i] * ft, flow[:, i] * ft ** 3
        k = settled(q)
        m, most = (k + int(s[k:].argmax()) for s in (high, np.abs(q)))
        here, tail = float(high[m]), level[:, i + 1] * ft

        def needs(j: int) -> np.ndarray:
            """The least levels at the two cross sections above the edge for the flow of this moment."""
            return low_water([a, x, y], lambda s: abs(float(q[j])), 1.0, deep=max(here, float(tail[j])) - min(z.bed for z in (a, x, y)) + 20.0, held={2: float(tail[j])})[:2]

        at_top = needs(m)
        high_ft = here - max(float(at_top.mean()), float(needs(most).mean()) if most != m else -np.inf)
        out.append(Fall(rows["RS"][i].decode(errors="replace").strip(), float(below_first[i]), x.bed - y.bed, high_ft, (float(tail[m]) - x.bed) / max(float(at_top[1]) - x.bed, 0.1), i))
    return out


def seen(hdf: Path, sc) -> list[Fall]:
    """Every steep fall of a model of OpenEAP's in one finished flood."""
    import h5py

    v = sc.valley
    if not (at := {v[i].rs: v[i].s for i in steep(sc)}):
        return []
    with h5py.File(hdf, "r") as f:
        rs = [x["RS"].decode(errors="replace").strip() for x in f[f"{ras_read.SECTIONS}/Attributes"][()]]
        return [replace(q, s=at[q.rs]) for q in measured(f, [rs.index(x) for x in at])]


def wanted(sc, there: Iterable[Fall], have: dict[str, Weir], never: set[str]) -> Optional[dict[str, Weir]]:
    """The weirs that this flood's geometry needs, by the river station above each, or None where it is right as it is. have: those that it has already; never: where one would be wrong or HEC-RAS did not get through
    with one. The falls that the flood covers are added here. None where a side stream comes in, because HEC-RAS refuses an inflow next to a structure, and it wants two cross sections between two structures. Where
    another flood has a weir, this one begins as high."""
    there, v, others = list(there), sc.valley, {}
    for w in (x for of in sc.falls.values() for x in of.items()):
        others[w[0]] = max(others.get(w[0], 0.0), w[1].over_ft)
    never |= {q.rs for q in there if q.rs in have and q.covered > COVERED}
    at, joins = {x.rs: i for i, x in enumerate(v)}, {q.name for q in sc.inflows}
    out = {rs: w for rs, w in have.items() if rs not in never}
    kept = len(out)
    for q in sorted(there, key=lambda q: -q.high_ft):
        i = at[q.rs]
        if q.high_ft <= HELD_FT or q.covered >= FREE or q.rs in have or q.rs in never or joins & {x.rs for x in v[i - 1:i + 2]} or any(abs(at[rs] - i) < 2 for rs in out):
            continue
        over = others.get(q.rs) or max(OVER_FT, OVER * (v[i - 1].bed - v[i].bed))
        if over <= q.high_ft - SPARE_FT:
            out[q.rs] = Weir(q.high_ft, over, held=q.rs in others)
    return None if kept == len(have) and len(out) == kept else out


def higher(have: dict[str, Weir], never: set[str]) -> dict[str, Weir]:
    """The weirs for the next try after HEC-RAS broke off with these: those that no run got through with stand higher, and one that would no longer bring the water down goes. It is added to never. HEC-RAS doesn't
    say which one it breaks off at. Those that another flood got through with are the last to be raised."""
    out, new = {}, any(not w.stands and not w.held for w in have.values())
    for rs, w in have.items():
        if w.stands or w.held and new:
            out[rs] = w
        elif HIGHER * w.over_ft <= w.high_ft - SPARE_FT:
            out[rs] = replace(w, over_ft=HIGHER * w.over_ft)
        else:
            never.add(rs)
    return out


def proven(have: dict[str, Weir], never: set[str]) -> dict[str, Weir]:
    """The weirs that some flood got through with. The others are added to never."""
    never |= {rs for rs, w in have.items() if not w.stands and not w.held}
    return {rs: w for rs, w in have.items() if rs not in never}


def weir(x, y, over_ft: float) -> list[str]:
    """The lines of one in the geometry file, between the cross sections x and y."""
    line = simple(x.sta, x.z + over_ft)
    return [f"Type RM Length L Ch R = 5 ,{_name(f'{(float(x.rs) + float(y.rs)) / 2:.0f}', 8)},,,", "Node Name=Steep fall", f"Node Last Edited Time={datetime.now():%b/%d/%Y %H:%M:%S}", "IW Pilot Flow=0",
            f"#Inline Weir SE= {len(line)} ", *pairs(line, 5, 8), "IW Dist,WD,Coef,Skew,MaxSub,Min_El,Is_Ogee,SpillHt,DesHd", f"{DIST_FT:g},{min(WIDE_FT, x.lengths[1] / 3):g},{COEF:g},0,0.98,, 0 ,,,,,", ""]


def give(sc, pl, number: int, weirs: dict[str, Weir], prj: Path, version: str) -> None:
    """Give one flood its own geometry file with these weirs, by the river station above each, or take that file away where there are none. number: of its plan."""
    from .ras1d_files import geometry

    if weirs:
        sc.falls[pl.sid], pl.geometry = dict(weirs), 1 + number
        ras_files.put(prj.with_suffix(f".g{pl.geometry:02d}"), geometry(sc, version, falls=weirs, title=f"{sc.title[:40]}, {pl.title.lower()}, weirs at steep falls"))
    else:
        sc.falls.pop(pl.sid, None)
        for x in ("", ".hdf"):
            take_away(prj.with_suffix(f".g{1 + number:02d}{x}"))
        pl.geometry = 1
    titles = {}
    for f in sorted(prj.parent.glob(f"{prj.stem}.g[0-9][0-9]")):
        titles[int(f.suffix[2:])] = re.match(r"Geom Title=([^\r\n]*)", f.read_bytes()[:200].decode("ascii", "replace")).group(1)
    text = re.sub(r"(?m)^Geom File=g\d\d *\n", "", prj.read_bytes().decode("ascii", "replace").replace("\r\n", "\n"))
    ras_files.put(prj, text.replace("English Units\n", "English Units\n" + "".join(f"Geom File=g{i:02d}\n" for i in titles), 1))
    ras_files.put(prj.with_suffix(".rasmap"), ras_files.mapper(titles))


def told(sc, plans: list) -> list[str]:
    """What a person has to know about them, a note for all floods with weirs at the same falls."""
    at, by = {x.rs: i for i, x in enumerate(sc.valley)}, {}
    for pl in plans:
        if there := sc.falls.get(pl.sid):
            by.setdefault(tuple(sorted(there, key=lambda rs: at[rs])), []).append(pl)
    out = []
    for rows, floods in by.items():
        all_ = [sc.falls[pl.sid][rs] for pl in floods for rs in rows]
        i = max(rows, key=lambda rs: max(sc.falls[pl.sid][rs].high_ft for pl in floods))
        x, y, high = sc.valley[at[i]], sc.valley[at[i] + 1], max(w.high_ft for w in all_)
        names = f"In the {floods[0].title.lower()} run" if len(floods) < 2 else f"In the runs {in_a_row([f'“{pl.title.lower()}”' for pl in floods])}"
        over = sorted({f"{f([w.over_ft for w in all_]):.1f}" for f in (min, max)}, key=float)
        places = ", ".join(f"{sc.valley[at[rs]].s / 5280:.1f}" for rs in rows[:8]) + (" and others" if len(rows) > 8 else "")
        out.append(f"{names} a weir stands across the river at {len(rows)} place{'s' if len(rows) > 1 else ''} where the ground falls steeply (mile {places}). HEC-RAS's 1D finite "
                   f"volume solver held the water above such a place up to {high:.1f} ft higher than the flow needs ({x.s / 5280:.1f} miles below the dam, where the stream falls {x.bed - y.bed:.0f} ft), and a small flood can "
                   f"stop there. The crest follows the ground {' to '.join(over)} ft above it, because HEC-RAS breaks off with a lower one, so the water right above it stands about that much too high. The model has a "
                   f"geometry file of its own for it ({', '.join(f'g{pl.geometry:02d}' for pl in floods)}).")
    return out


__all__ = ["Fall", "Weir", "give", "higher", "measured", "places", "proven", "seen", "steep", "told", "wanted", "weir"]
