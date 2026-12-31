"""FEMA's own HEC-RAS model as the lower part of OpenEAP's 1D model. The geometry file (.g01) of a published study has what no lidar shows: the bed under the water, the bridges and culverts as they were surveyed,
the roughness, and the ground that carries no flow. OpenEAP builds the dam, its reservoir and the stretch down to the study's first section by itself, and takes the study's sections and bridges from there on as they
stand in the file. Only the ends of a section can become longer, with the ground of the lidar, where the flood of a dam failure stands higher than the study's own floods.

What is not taken over: sections of rivers that ours does not run along, and the study's tables for unsteady flow, which OpenEAP sizes for its own flood."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Collection, Mapping, Optional, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from . import roads, still, their_friction, their_roads
from .hms_model import HecError
from .ras1d import CALM, MAX_N, SWITCHES, Section, Water, _joins, _lowest_between, low_water, switching
from .ras1d_files import BY_HAND, GATE, HEADWATER, TAILWATER
from .ras_files import Inflow, fit
from .ras_scene import FT_PER_MI, Reach, folder, projection
from .road_files import WEIR, simple
from .roads import CULVERTS
from .their_roads import SAME_ROAD_FT

XS, CULVERT, BRIDGE, MULTIPLE, INLINE, LATERAL = 1, 2, 3, 4, 5, 6
BETWEEN = (CULVERT, BRIDGE, MULTIPLE, INLINE)  # kinds that stand between two sections and stop the flow there
SHARED = "BC Mult="  # the part of the sections that one of several openings has
APART_FT = 60.0  # our last own section stands at least this far above the study's first one
OUTWARD_FT, OUTWARD_STEP_FT = 3000.0, 10.0  # how far, and in what steps, a section's end may go on in the lidar
TABLE_OVER_FT = 5.0
OVER_FT = 2.0  # above the flood
DEEP_FT = 150.0  # the deepest water that an estimate of it looks for
SHORT_OF_FT = 10.0  # a section made longer ends so far before another one
SHUT_OVER_FT = 1.0  # about the velocity head of a study's flood: with a wide plain open just at its level, HEC-RAS finds a second answer in which the water stands still that much higher
BENDS_DEG = (0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)  # a section made longer may turn so far at the study's end to get past another one
LEAST_BESIDE = 0.2  # of the way along the channel, or straight across. With 0.4, as in ras1d.build, the sections of a winding river in North Dakota (ND00039) held 11% more than the ground has room for, below 54 dams they hold at most 2% more now
NO_GROUND = -9000.0
_HIGH_FLOW = re.compile(r"^(BR Coef=(?:[^,]*,){8})\s*-1\s*(,.*)$", re.S)  # the ninth value: -1 the energy equation, 0 pressure flow and a weir
_ONE_EQUATION = re.compile(r"^(BR Coef=)(?!\s*-1\s*,\s*0\s*,\s*0\s*,)[^,]*,[^,]*,[^,]*(,.*)$", re.S)  # the first three values: energy, momentum, Yarnell
NOT_THERE_FT = 500.0
OWN_SECTIONS = re.compile(r"road banks? (is|are) (blocked|open)|^Not in this 1D model|cross sections (the valley opens|end on ground|the lidar shows something|ground behind a bank)|acres of side valleys")  # notes on what the study's sections replace
SAME_LINE_FT = 40.0  # a section of the model and one of the map this close are the same
HUNDRED = re.compile(r"(?<!\d)100(?!\d)|(?<![\d.])(?<!\d_)0*1(\.0*)?[\s_-]*(%|pct|per|pac|ac[ep]?\b|aep|annual|p\b)|(?<!\d)0?\.01(?!\d)|base\s*flood|\bbfe\b", re.I)  # the name of a profile of the 100-year flood
OTHER_FLOW = 0.005  # share by which two flows differ that count as different ones
SAME_STATION = 0.1  # share of the way to the next section by which the names of one section can differ between a flow and a geometry file
NOT_PLAIN = re.compile(r"\+|plus?(?![a-z])|min(us)?(?![a-z])|-\s*$|floodway|fw|future", re.I)  # the bounds of the 100-year flood are called 1PAC_Plus, 1pct_plu, 1pct_min, 100minus, 100yr-
ROAD_FT = 200.0  # so far to both sides of an opening the road's top is the study's
BESIDE_FT = 10.0  # and so far outside the study's sections above and below the road, a bank of the lidar is still that road
MOST_POINTS = 490  # HEC-RAS takes 500 at a section
SLOT_FT = 0.1  # so wide is the slot of slots.py
ODD, ODD_FT = 3.0, 500.0  # a length beside the channel that is so many times the channel's, and so long, is hardly what the study meant
ROOM_POINTS = 40  # so many of them the ground past an end may need
AT_THE_DAM_FT = 1500.0  # so far below our dam the study's own picture of it can stand
IDLE_FT = 0.25  # a weir whose crest is no more than this above the bed of the section below it holds nothing back
FAR_OFF_FT = 300.0  # a stretch of the study whose channel lies further than this from our river, and three times as far as that of another one beside it, is another stream
GO_ON_FT = 1320.0  # where the study's sections end so far above the end that the project asks for, our own go on from there


@dataclass
class TheirSection:
    rs: str
    line: np.ndarray  # in the study's own coordinates until `moved`
    sta: np.ndarray
    z: np.ndarray
    banks: tuple[float, float]
    n: list[tuple[float, float]]  # (from station, Manning's n)
    lengths: tuple[float, float, float]
    body: list[str]  # all other lines of the file, as they are
    after: list[list[str]] = field(default_factory=list)  # the structures below it, one list of lines each
    aside: list[list[str]] = field(default_factory=list)  # those along its bank, over which water leaves the river
    alone: bool = False  # low flow under its bridge by the energy equation alone, see one_equation
    over: bool = False  # water runs over the road below it as soon as it stands above that road's lowest point, see from_its_crest
    calm: bool = False  # ground beside its stream carries only the water above its rim, and not as in the file, see above_rims
    past: Optional[float] = None  # ground beside its road whose rim stands below this level flows from the bed up, and not only once the water is over the rim, see past_rims
    full: Optional[list] = None  # its body with those rims
    banked: bool = False  # a weir stands right below it, and ground beside its stream carries only the water above its rim, see beside_a_weir
    closed: bool = False  # a road of the list stands below it, and not what the study has there, see their_roads.py
    n_by: tuple[float, float, float] = (1.0, 1.0, 1.0)  # its roughness left of the channel, in it and right of it is so many times the study's, see their_friction.py
    own_n: Optional[list[tuple[float, float]]] = None  # the study's own roughness, where n is another one
    breach: float = 1.0  # on top of that it has so many times the roughness, as right below every dam that fails, see their_friction.below_dam
    carried: bool = False  # what the water loses where the valley widens and narrows is in that roughness, too
    slot: Optional[tuple[float, float]] = None  # (from station, down to level) of the narrow slot beside its channel, see slots.py
    known: Optional[tuple[float, float]] = None  # (level, flow) of the study's 100-year flood there in HEC-RAS's steady flow, with the model as it stands in FEMA's file, see stood
    drowned: bool = False  # high water at its bridge is pressure flow and a weir and not the study's energy equation, see under_water
    flat: bool = False  # in the table of the road beside it nothing is lost where the water narrows and widens, see under_water
    settled: bool = False  # no other table of its bridge came closer to that flood, see road_tables.Tries
    named_cfs: Optional[float] = None  # the flow that its flow file names here, where HEC-RAS takes another one, see entry_at
    again: bool = False  # it is the double of a section beside a structure, for a side stream to come in, see their_roads.for_the_streams

    def room(self) -> int:
        """How many points HEC-RAS takes in it: obstructions and levees count as points too."""
        return MOST_POINTS - sum(4 * _count(y) for y in self.body if y.startswith("#Block Obstruct")) - 4 * sum(y.startswith("Levee=") for y in self.body)

    def _still(self) -> tuple[int, int]:
        """Where the lines of the ground without flow begin and end in the body. Twice the same number: there are none."""
        i = next((i for i, y in enumerate(self.body) if y.startswith("#XS Ineff=")), None)
        if i is None:
            return (k := next((i for i, y in enumerate(self.body) if y.startswith("Bank Sta=")), len(self.body))), k
        j = self._rows(i)
        return i, j + 2 if j < len(self.body) and self.body[j].startswith("Permanent Ineff") else j

    def _rows(self, i: int) -> int:
        """Where the numbers end that belong to the heading on line i. Some files have the heading alone."""
        j = min(i + 1 - (-3 * _count(self.body[i]) // 9), len(self.body))
        return next((k for k in range(i + 1, j) if self.body[k][:1].isalpha()), j)

    def _set_apart(self, i: int) -> list[tuple[int, float, float, float]]:
        """(number, from station, to station, level) of each piece of ground that the lines from i on set apart: without flow, or blocked. One that has no level there never carries any flow: its level is
        endless. HEC-RAS has it so for both, in its tables of a section and in steady flow. Read as open ground, the field below the low dam in OH00515 made the flow area five times as large there, and the roughness that is carried over
        to the solver of a dam failure (their_friction.py) held that flood 1.8 ft too high."""
        many, two = _count(self.body[i]), self.body[i].split(",")[1].strip() == "0"  # one from the left end on and one up to the right end, whatever stands there for the ends
        t = "".join(y.ljust(72)[:72] for y in self.body[i + 1:self._rows(i)])
        v, out = [t[8 * k:8 * k + 8].strip() for k in range(3 * many)], []
        for k in range(many):
            a, b, level = v[3 * k:3 * k + 3]
            a, b = ("" if two and k == 0 else a), ("" if two and k else b)
            if a or b:
                out.append((k, float(a or self.sta[0]), float(b or self.sta[-1]), float(level or "inf")))
        return [q for q in out if not any(map(math.isnan, q[1:]))]  # some files have the word NaN there, and HEC-RAS takes nothing from such a piece

    def still(self) -> list[tuple[float, float, float, str]]:
        """(from station, to station, level, T or F): the ground that carries no flow below that level. T: above it only the water over it flows, F: all of it does. Endless levels are T: nothing ever flows there."""
        i, j = self._still()
        if i == j:
            return []
        many = _count(self.body[i])
        f = (self.body[j - 1] if j > self._rows(i) else "").ljust(8 * many)
        return [(a, b, level, "T" if level == math.inf else f[8 * k:8 * k + 8].strip() or "F") for k, a, b, level in self._set_apart(i)]

    def held_off(self) -> list[tuple[float, float, float, str]]:
        """What else keeps water off its ground, written as in `still`: behind a levee nothing flows until the water is over its top, and over what is blocked only the water above that flows."""
        out = []
        for i, y in enumerate(self.body):
            if y.startswith("#Block Obstruct"):
                out += [(a, b, top, "T") for _, a, b, top in self._set_apart(i)]
            elif y.startswith("Levee="):
                v = [q.strip() for q in y.split("=", 1)[1].split(",")] + [""] * 6
                for there, sta, top, left in ((v[0], v[1], v[2], True), (v[3], v[4], v[5], False)):
                    if there not in ("", "0") and sta:  # without a height its top is the ground there
                        at = float(sta)
                        out.append((float(self.sta[0]) if left else at, at if left else float(self.sta[-1]), float(top or np.interp(at, self.sta, self.z)), "F"))
        return out

    def with_slot(self, low: float) -> "TheirSection":
        """With a slot down to this level (slots.py): left of its channel, else right of it, where the study's ground goes on and neither a levee nor a blocked place keeps the water off. Else at the lowest point of the channel."""
        off, (lo, hi) = self.held_off(), self.banks
        beside = [a for a in (lo - 2 * SLOT_FT, hi + SLOT_FT) if self.sta[0] < a and a + SLOT_FT < self.sta[-1] and not any(p < a + SLOT_FT and a < q for p, q, *_ in off)]
        there = (self.sta >= lo) & (self.sta <= hi)
        at = beside[0] if beside else float(self.sta[int(np.where(there if there.any() else True, self.z, np.inf).argmin())]) - SLOT_FT / 2
        full = self.room() + 10  # what HEC-RAS takes
        return replace(self if len(self.sta) + 4 <= full else _thinner(self, full - 4), slot=(round(max(at, float(self.sta[0]) + 0.01), 2), low))

    def ground(self) -> tuple[np.ndarray, np.ndarray]:
        """(stations, elevations) as HEC-RAS gets them, with the slot."""
        if self.slot is None:
            return self.sta, self.z
        a, low = self.slot
        b = round(a + SLOT_FT, 2)
        (za, zb), left, right = np.interp((a, b), self.sta, self.z), self.sta < a, self.sta > b
        return np.r_[self.sta[left], a, a, b, b, self.sta[right]], np.r_[self.z[left], za, low, low, zb, self.z[right]]

    def with_strip(self, crest: np.ndarray, under: float) -> "TheirSection":
        """With a strip past its end for the part of a closed road's crest that has no room in it, as ras1d_files._section has it for our own sections. crest: ras1d.rest_of_crest; under: so far its ground stands below."""
        end, (i, j), most = float(self.sta[-1]), self._still(), self.room() - len(crest) - 2
        x = self if len(self.sta) <= most else _thinner(self, most)  # some of FEMA's sections have all the points that HEC-RAS takes
        sta = np.r_[x.sta, end + 0.5, end + 1.0 + crest[:, 0], end + 2.0 + crest[-1, 0]]
        z = np.r_[x.z, x.z[-1], crest[:, 1] - under, max(crest[-1, 1], x.z[-1]) + 60.0]
        still = [*self.still(), (end, round(float(sta[-1]), 1), float(crest[0, 1]), "T")]
        return replace(self, sta=sta, z=z, body=[*self.body[:i], *_still_lines(still), *self.body[j:]])

    def no_stiller(self, top: tuple[np.ndarray, np.ndarray]) -> "TheirSection":
        """Beside a closed road: with ground without flow that carries water at the latest once it runs over the road there. top: the road by the stations from the section's left end.

        FEMA has that ground still up to the level at which its flood would get over the road beside its bridge. Our road is the lidar's, and it can be lower there. HEC-RAS lets no water over a road in front of still ground: at a highway in
        Kentucky (KY00209) a low place of the road stood behind ground that was still for 17.6 ft more, and the design flood stood 25 ft over it."""
        (i, j), still = self._still(), self.still()
        low = [(a, b, min(level, round(_lowest_between(top, a - self.sta[0], b - self.sta[0]), 2)), how) for a, b, level, how in still]
        return self if low == still else replace(self, body=[*self.body[:i], *_still_lines(low), *self.body[j:]])

    def above_rims(self) -> "TheirSection":
        """With ground without flow that lets only the water above its rim flow. As in most of FEMA's files (F) it carries flow with all of its depth as soon as the water stands over the rim. A steady flood does not mind that.
        Below a dam in Kentucky a dam failure's flood of 57,000 cfs had an old weir and a road with culverts 50 ft apart in it, and when the water passed the rim between them HEC-RAS lost its solution with every way of computing."""
        if self.full is not None:
            return replace(self, past=None, full=None, body=self.full).above_rims()  # nothing switches on and off beside its road then
        (i, j), still = self._still(), self.still()
        return self if all(q[3] == "T" for q in still) else replace(self, calm=True, body=[*self.body[:i], *_still_lines([(*q, "T") for *q, _ in still]), *self.body[j:]])

    def past_rims(self, level: float) -> "TheirSection":
        """With ground that flows from the bed up where FEMA's file keeps it without flow only until the water stands over its rim (F) and that rim is below this level. A flood above the rims does not feel the difference.
        HEC-RAS's table for a road does: with the rim right beside the road it works out a flow with the water at the rim once without and once with that ground, does not come to rest, and takes the higher level, which then
        holds for all larger flows. At a cart path below a dam in Arkansas (AR00013) with rims at 362.8 and 363.8 ft it held 369.1 ft from 5,435 to 31,888 cfs. FEMA's 19,684 cfs stand at 367.1 there, and without the rims the
        table was right. Rims at or above this level that an earlier call has taken out are there again."""
        x = self if self.full is None else replace(self, past=None, full=None, body=self.full)
        (i, j), still = x._still(), x.still()
        stays = [q for q in still if q[3] == "T" or q[2] >= level]
        if len(stays) == len(self.still()):
            return self
        return x if len(stays) == len(still) else replace(x, past=level, full=x.body, body=[*x.body[:i], *(_still_lines(stays) if stays else []), *x.body[j:]])

    def station_at(self, p) -> float:
        """The section's station where its line passes this place."""
        line = LineString(self.line)
        return float(self.sta[0] + line.project(Point(*p)) / max(line.length, 1e-9) * (self.sta[-1] - self.sta[0]))


def _still_lines(still: list[tuple]) -> list[str]:
    """The lines of a geometry file for it, see TheirSection.still. An endless level is left out, as in FEMA's files."""
    v = [fit(c) if c < math.inf else " " * 8 for *q, _ in still for c in q]
    return [f"#XS Ineff= {len(still)} ,-1 ", *("".join(v[i:i + 9]) for i in range(0, len(v), 9)), "Permanent Ineff=", "".join((q[3] if q[2] < math.inf else "F").rjust(8) for q in still)]


@dataclass
class TheirReach:
    river: str
    reach: str
    sections: list[TheirSection]
    center: Optional[np.ndarray] = None  # the stream's line in the study's model


def _numbers(lines: Sequence[str], width: int, count: int) -> list[float]:
    """HEC-RAS writes columns without blanks between them. A blank one is no number."""
    out: list[float] = []
    for x in lines:
        for i in range(0, len(x.rstrip()), width):
            if len(out) == count:
                return out
            out.append(float(x[i:i + width]) if x[i:i + width].strip() else np.nan)
    return out


def _count(line: str) -> int:
    return int(line.split("=")[1].split(",")[0])


def _cross_section(head: str, lines: list[str]) -> Optional[TheirSection]:
    bits = [q.strip() for q in head.split("=")[1].split(",")]
    got, body, i = {}, [], 0
    while i < len(lines):
        x = lines[i]
        key = x.split("=")[0]
        take = {"XS GIS Cut Line": lambda c: (16, 2 * c, 4), "#Sta/Elev": lambda c: (8, 2 * c, 10), "#Mann": lambda c: (8, 3 * c, 9)}.get(key)
        if take is None:
            if key not in ("XS HTab Starting El and Incr", "XS HTab Horizontal Distribution", "Node Photo", "Node Last Edited Time"):
                body.append(x)
            i += 1
            continue
        width, many, per = take(_count(x))
        rows = -(-many // per)
        got[key] = np.array(_numbers(lines[i + 1:i + 1 + rows], width, many))
        i += 1 + rows
    banks = next((x for x in body if x.startswith("Bank Sta=")), None)
    if "XS GIS Cut Line" not in got or "#Sta/Elev" not in got or "#Mann" not in got or banks is None:
        return None
    sta, z = got["#Sta/Elev"].reshape(-1, 2).T
    lengths = tuple(float(q) if q else 0.0 for q in (bits[2:5] + ["", "", ""])[:3])
    edges = [float(q) if q.strip() else end for q, end in zip(banks.split("=")[1].split(","), (sta[0], sta[-1]))]  # without banks the whole section is channel
    return TheirSection(bits[1], got["XS GIS Cut Line"].reshape(-1, 2), sta, z, (float(edges[0]), float(edges[1])),
                        [(float(a), float(n)) for a, n, _ in got["#Mann"].reshape(-1, 3)], lengths, body)


def _apart(lines: list[str]) -> list[str]:
    """The blocked obstructions of a section so that none lies over another: HEC-RAS refuses that today, older versions took it (FEMA's model of Hurricane Creek, Arkansas). Where two do, the higher one blocks. One without a level
    (Niver Creek, Colorado) blocks all water over its width, however high that stands."""
    at = next((i for i, x in enumerate(lines) if x.startswith("#Block Obstruct") and x.rstrip().endswith("-1")), None)
    if at is None or not (many := _count(lines[at])):
        return lines
    rows = -(-many // 3)
    t = "".join(y.ljust(72)[:72] for y in lines[at + 1:at + 1 + rows])
    v = [t[8 * k:8 * k + 8].strip() for k in range(3 * many)]
    v = sorted(row for a, b, top in zip(v[::3], v[1::3], v[2::3]) if a and b and not any(map(math.isnan, row := (float(a), float(b), float(top or "inf")))))
    if all(b[0] >= a[1] for a, b in zip(v, v[1:])):
        return lines
    out, edges = [], sorted({x for row in v for x in row[:2]})
    for a, b in zip(edges, edges[1:]):
        tops = [z for s, e, z in v if s <= a and e >= b]
        if tops and out and out[-1][1] == a and out[-1][2] == max(tops):
            out[-1][1] = b
        elif tops:
            out.append([a, b, max(tops)])
    flat = [" " * 8 if x == math.inf else _eight(x) for row in out for x in row]
    return [*lines[:at], f"#Block Obstruct= {len(out)} ,-1 ", *("".join(flat[i:i + 9]) for i in range(0, len(flat), 9)), *lines[at + 1 + rows:]]


def read(f: Path) -> list[TheirReach]:
    """The reaches of a HEC-RAS geometry file, each with its sections from the upper end down."""
    text = Path(f).read_bytes().decode("cp1252", "replace").replace("\r\n", "\n")
    out = []
    for part in re.split(r"^(?=River Reach=)", text, flags=re.M)[1:]:
        river, reach = (q.strip() for q in part.split("\n", 1)[0].split("=")[1].split(",")[:2])
        mine, top = TheirReach(river, reach, []), part.split("\n")
        if (at := next((i for i, x in enumerate(top[:5]) if x.startswith("Reach XY=")), None)) is not None and (many := _count(top[at])) > 1:
            mine.center = np.array(_numbers(top[at + 1:at + 1 + -(-many // 2)], 16, 2 * many)).reshape(-1, 2)
        for block in re.split(r"^(?=Type RM Length L Ch R)", part, flags=re.M)[1:]:
            lines = block.rstrip("\n").split("\n")
            kind = int(lines[0].split("=")[1].split(",")[0])
            # what belongs to the whole geometry stands after the last block
            stop = next((i for i, x in enumerate(lines) if re.match(r"(Storage Area|Connection|LCMann|Chan Stop Cuts|Junct Name|Use User Specified Reach Order|GIS Ratio)", x)), len(lines))
            lines = [x for x in lines[:stop]]
            if kind == XS and any(re.match(r"#Sta/Elev=\s*0\b", x) for x in lines):
                continue  # a section that somebody began and never drew
            if kind == XS:
                if (x := _cross_section(lines[0], _apart(lines[1:]))) is None:
                    raise HecError(f"The cross section {lines[0].split(',')[1].strip()} of {Path(f).name} has no line on the map, so nobody knows where it stands.")
                mine.sections.append(x)
            elif (kind == LATERAL or kind in BETWEEN) and mine.sections:
                (mine.sections[-1].aside if kind == LATERAL else mine.sections[-1].after).append([lines[0], *(x for x in lines[1:] if not x.startswith(("Node Photo", "Node Last Edited Time", "BC HTab", "BC Use User HTab")))])
        there = {x.rs for x in mine.sections}
        for x in mine.sections:  # HEC-RAS passes over a section that is named beside a bank and has gone since
            x.aside = [[_in_reach(y, river, reach) for y in k if not y.startswith(HEADWATER) or beside([y]) <= there] for k in x.aside]
        for i, x in enumerate(mine.sections):
            x.aside = [_met(k, mine.sections[i:]) for k in x.aside]
        if mine.sections:
            out.append(mine)
    return out


def _met(lines: list[str], row: Sequence[TheirSection]) -> list[str]:
    """A structure along the bank, with the stations at which the sections meet it. row: the section above it and all below. HEC-RAS works them out before each run where a file has none, by the lines on the map if the structure
    has one there. Below a dam in Nevada (NV00147) it refused the whole geometry as soon as a section got longer than in the study: "mismatch between the start of the headwater/tailwater connection data and the river
    station". So they are worked out here, from the study's own lines or else from its lengths on that side of the river, and the structure's line goes: HEC-RAS takes it for nothing else."""
    word = lambda s: next((y.split("=")[1].split(",")[0].strip() for y in lines if y.startswith(s)), "")  # noqa: E731
    at = next((i for i, y in enumerate(lines) if y.startswith("Lateral Weir SE=")), None)
    if at is None or (many := _count(lines[at])) < 2 or word(BY_HAND) == "-1":
        return lines
    end = at + 1 + -(-many // 5)
    top = _numbers(lines[at + 1:end], 8, 2 * many)[::2]
    side = {"0": 0, "3": 2}.get(word("Lateral Weir Pos="), 1)  # left end of the sections, right end, or beside the channel
    start = top[0] - max(float(word("Lateral Weir Distance=") or 0), 0.0)
    drawn = next((i for i, y in enumerate(lines) if y.startswith("Lateral Weir Centerline=")), None)
    points = 0 if drawn is None else _count(lines[drawn])
    met = None
    if points > 1 and side != 1:
        way = LineString(np.array(_numbers(lines[drawn + 1:drawn + 1 + -(-points // 2)], 16, 2 * points)).reshape(-1, 2))
        met = [start]
        for x in row[1:]:
            p = Point(x.line[-1 if side else 0])
            met.append(top[0] + (top[-1] - top[0]) * (s := way.project(p) / way.length) + (p.distance(way) if s == 1 else 0.0))
            if s == 1:
                break
    if met is None or met[-1] < top[-1] or np.diff(met).min(initial=1.0) <= 0 or len(met) < 2 or met[1] <= top[0]:
        met = [start]
        for x in row[:-1]:
            met.append(met[-1] + x.lengths[side])
            if met[-1] >= top[-1]:
                break
        if met[-1] < top[-1] or np.diff(met).min(initial=1.0) <= 0 or met[1] <= top[0]:
            return lines
    gone = set() if drawn is None else set(range(drawn, drawn + 1 + -(-points // 2)))
    rest = [y for i, y in enumerate(lines) if i not in gone and not y.startswith((HEADWATER, BY_HAND))]
    end -= sum(i < end for i in gone)
    return [*rest[:end], f"{BY_HAND}-1", *(f"{HEADWATER}{x.rs:<8},{s:.2f}" for x, s in zip(row, met)), *rest[end:]]


def _in_reach(x: str, river: str, reach: str) -> str:
    """The line that says where the water over a bank goes: the river station alone where it is in the same reach, and nothing behind it for other rivers and storage areas, which our model does not have."""
    if not x.startswith(TAILWATER):
        return x
    to = [q.strip() for q in x[len(TAILWATER):].split(",")]
    return TAILWATER + (to[2] if to[:2] == [river, reach] and len(to) > 2 else "")


def in_feet(geometry: str, flow: str) -> tuple[str, str]:
    """A study in metric units (Iowa's are) as the same one in feet and cfs. The lines on the map stay in their own coordinates. Only for a geometry without bridges, culverts and weirs: their lines hold too
    many numbers of other kinds."""
    m, out, lines, i = 1 / 0.3048, [], geometry.replace("\r\n", "\n").split("\n"), 0
    num = lambda v: "".join(_eight(q) for q in v)  # noqa: E731

    def many(count: int, per: int, scale: Sequence[float]) -> None:  # the numbers under a heading, each times its place's scale
        nonlocal i
        rows = -(-count // per)
        v = _numbers(lines[i + 1:i + 1 + rows], 8, count)
        v = [q * scale[k % len(scale)] for k, q in enumerate(v)]
        out.extend(num(v[k:k + per]) for k in range(0, len(v), per))
        i += rows

    while i < len(lines):
        x = lines[i]
        if x.startswith("Type RM Length L Ch R"):
            bits = x.split("=", 1)[1].split(",")
            if int(bits[0]) != XS:
                raise HecError("This study is in metric units and has bridges, culverts or weirs. OpenEAP can turn only cross sections into feet: convert the model in HEC-RAS (Options, Convert Project Units) first.")
            x = "Type RM Length L Ch R =" + ",".join([*bits[:2], *(f"{float(q) * m:.2f}" if q.strip() else q for q in bits[2:])])
        elif x.startswith("Bank Sta="):
            x = "Bank Sta=" + ",".join(_eight(float(q) * m).strip() if q.strip() else q for q in x.split("=", 1)[1].split(","))
        out.append(x)
        if x.startswith("#Sta/Elev"):
            many(2 * _count(x), 10, (m,))
        elif x.startswith("#Mann"):
            many(3 * _count(x), 9, (m, 1.0, 1.0))
        elif x.startswith(("#XS Ineff", "#Block Obstruct")):
            many(3 * _count(x), 9, (m,))
        elif x.startswith("Levee="):
            raise HecError("This study is in metric units and has levees, which OpenEAP can't turn into feet: convert the model in HEC-RAS (Options, Convert Project Units) first.")
        i += 1
    q, rest, names = flow.replace("\r\n", "\n").split("\n"), 0, 0
    for k, x in enumerate(q):
        if x.startswith("Profile Names="):
            names = len(x.split("=", 1)[1].split(","))
        elif x.startswith("River Rch & RM="):
            rest = names
        elif rest > 0:
            v = _numbers([x], 8, min(rest, 10))
            q[k], rest = num([y * 35.3147 for y in v]), rest - max(len(v), 1)
    return "\n".join(out), "\n".join(q)


def _eight(v: float) -> str:
    """A number in one of HEC-RAS's columns."""
    for d in (3, 2, 1, 0):
        if len(t := f"{v:.{d}f}") <= 8:
            return t.rjust(8)
    return f"{v:8.2g}"


def hundred(names: Sequence[str]) -> list[int]:
    """Which profiles of a flow file are its 100-year flood, by their names. FEMA's studies write 100yr, 1%, 1-PCT, 01pct, 1PAC (percent annual chance) or .01, and some only the percents: 10, 4, 2, 1, 0.2. An approximate study
    computes one flood and gives it no name."""
    if len(names) == 1:
        return [0]
    plain = {i: x.strip() for i, x in enumerate(names) if not NOT_PLAIN.search(x)}
    if there := [i for i, x in plain.items() if HUNDRED.search(x)]:
        return there
    bare = {i: float(x.replace("_", ".")) for i, x in plain.items() if re.fullmatch(r"\d*[._]?\d+", x)}
    v = list(bare.values())  # and not the numbers of the profiles, or years: 1, 2, 5, 10, 25, 50
    return [i for i, x in bare.items() if x == 1.0] if len(bare) == len(plain) and (0.2 in v or 10.0 in v and v == sorted(v, reverse=True)) else []


def _station(rs: str) -> float:
    """A river station as a number. An interpolated section has a star behind its own."""
    return float(rs.strip().rstrip("*"))


def _flows_from(r: TheirReach, rs: str) -> tuple[Optional[int], bool]:
    """At which section of a reach a flow begins that the flow file names for this river station: the one with the same number, which can have more zeros behind it (6442.41 and 6442.410) or be a little off (48901.49 and 48901.51), or else
    the next one below it. None: it lies below the last section. With whether a section has that very number: HEC-RAS refuses a pair of files with a station that the geometry lacks, and 30 of 364 pairs of FEMA's have some."""
    v, have = _station(rs), [_station(s.rs) for s in r.sections]
    i = min(range(len(have)), key=lambda m: abs(have[m] - v))
    beside = [abs(have[i] - have[m]) for m in (i - 1, i + 1) if 0 <= m < len(have)]
    if abs(have[i] - v) <= SAME_STATION * min(beside, default=math.inf):
        return i, have[i] == v
    return next((m for m, q in enumerate(have) if q < v), None), False


def entry_at(at: Sequence[int], many: int) -> list[int]:
    """Which entry of its steady flow file HEC-RAS takes at each of the many sections of a reach, the uppermost first. at: the section at which each entry stands, in the file's order.

    HEC-RAS goes up the river. It keeps an entry while the section lies between that one and the next one in the file. Else it goes back two entries (to the first one, if that stands no longer upstream) and on from there as long as
    the next entry stands upstream. That finds the entry at the section or the next one above it, if the entries stand in the river's order. If not, it passes over some of them and says nothing. HEC does not write that down anywhere: it
    was found by trial with HEC-RAS 6.6, and it is right at all 4,258 sections of 45 files (docs/training_record.md, 341). 16 of 365 flow files of FEMA's are out of order, and FEMA's published levels came out of HEC-RAS that way."""
    last, k, out = len(at) - 1, -1, [0] * many

    def on(j: int, i: int) -> int:
        while j < last and at[j + 1] < i:
            j += 1
        return j

    for i in reversed(range(many)):
        if not (0 <= k < last and at[k] < i <= at[k + 1]):
            k = on(k - 2 if k >= 2 and at[k - 2] < i else 0, i)
            if k == last:
                k = on(0, i)
            if k < last and at[k + 1] == i:
                k += 1
        out[i] = k
    return out


def discharges(f: Path, reaches: list[TheirReach], profile: str = "") -> dict[int, float]:
    """The flow of the study's 100-year profile at each section (by id), as HEC-RAS reads it: its steady flow file (.f01) names those from which on another flow holds. A section keeps the flow that the file names for it, where HEC-RAS
    takes another one (entry_at). A pair of files that HEC-RAS refuses, because the geometry lacks some of the stations, is not the one that the study was computed with. That one is read as it is meant: below a dam in Iowa its flows stand
    out of order, too, and the study's levels belong to all of them. profile: its name, where none looks like one."""
    lines = Path(f).read_bytes().decode("cp1252", "replace").replace("\r\n", "\n").split("\n")
    if (names := next((x.split("=", 1)[1].split(",") for x in lines if x.startswith("Profile Names=")), None)) is None:
        raise HecError("That flow file names no profiles, so it is no steady flow file of HEC-RAS (.f01, .f02 and so on). An unsteady one (.u01) does not say which flow belongs to the 100-year flood.")
    looks = [i for i, x in enumerate(names) if x.strip() == profile] if profile and len(names) > 1 else hundred(names)
    if not looks:
        raise HecError(f"None of the profiles of {Path(f).name} looks like the 100-year flood: {', '.join(names)}.")
    k, rows, out, named, runs = looks[0], -(-len(names) // 10), {}, {}, True
    for i, x in enumerate(lines):
        if not x.startswith("River Rch & RM="):
            continue
        river, reach, rs = (q.strip() for q in x.split("=", 1)[1].split(",")[:3])
        q = _numbers(lines[i + 1:i + 1 + rows], 8, len(names))[k]
        for j, r in enumerate(reaches):
            if (r.river, r.reach) == (river, reach) and np.isfinite(q):
                m, same = _flows_from(r, rs)
                runs = runs and same
                if m is not None:
                    named.setdefault(j, []).append((m, float(q)))
    for i, x in enumerate(lines):  # how far the gates of a dam on the river stand open in that profile: height and number, side by side
        if x.startswith("Gate Openings="):
            river, reach, rs, gate = (q.strip() for q in x.split("=", 1)[1].split(",")[:4])
            v = _numbers(lines[i + 1:i + 1 + -(-len(names) // 5)], 8, 2 * len(names))[2 * k:2 * k + 2]
            for b in (b for r in reaches if (r.river, r.reach) == (river, reach) for s in r.sections for b in s.after if _station(b[0].split("=")[1].split(",")[1]) == _station(rs)):
                if len(v) == 2 and not any(y.startswith(f"{GATE}{gate},") for y in b):
                    b.append(f"{GATE}{gate},{v[0]:g},{v[1]:g}")
    for j, r in enumerate(reaches):
        at, there, last = [m for m, _ in named.get(j, [])], dict(named.get(j, [])), None
        took = entry_at(at, len(r.sections)) if runs and at != sorted(at) else None
        for m, s in enumerate(r.sections):
            s.named_cfs, last = None, there.get(m, last)
            if last is None:
                continue
            q = named[j][took[m]][1] if took and at[took[m]] <= m else last
            out[id(s.body)] = q  # the lines of a section stay the same object when it moves or grows
            if abs(q - last) > OTHER_FLOW * last:
                s.named_cfs = last
    return out


def coordinates(reaches: list[TheirReach], to_epsg: int, near: np.ndarray, known: Sequence[np.ndarray], river: Optional[np.ndarray] = None) -> int:
    """The coordinate system of a geometry file, which does not name it: that in which its section lines fall on those of the study's map. near: a point of our river, lon and lat; known: the map's lines in to_epsg.
    An approximate study has no lines on the map. river, in to_epsg: then the system in which most of its sections cross that."""
    from pyproj import Transformer
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_crs_info
    from pyproj.enums import PJType
    from pyproj.exceptions import ProjError
    from shapely import STRtree

    if not any(r.sections for r in reaches):
        raise HecError("That geometry file has no cross sections of a river. OpenEAP takes them, with the bridges and the roughness, out of the geometry file of a 1D model (.g01, .g02 and so on). A 2D model has none.")
    x, y = float(near[0]), float(near[1])
    tree = STRtree([Point(*np.mean(q, axis=0)) for q in (np.asarray(k)[[0, -1]] for k in known)] or [Point(1e12, 1e12)])
    points = np.vstack([s.line for r in reaches for s in r.sections])
    of = np.repeat(np.arange(sum(len(r.sections) for r in reaches)), [len(s.line) for r in reaches for s in r.sections])
    mids = np.array([s.line[[0, -1]].mean(axis=0) for r in reaches for s in r.sections])
    best, most, line = (np.inf, 0), (0, 0), LineString(river) if river is not None else None
    for c in query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, area_of_interest=AreaOfInterest(x - 0.05, y - 0.05, x + 0.05, y + 0.05)):
        try:
            to = Transformer.from_crs(int(c.code), to_epsg, always_xy=True)
            q = np.column_stack(to.transform(*mids.T))
        except ProjError:  # a grid that is no single system
            continue
        ok = np.isfinite(q).all(axis=1)
        if not ok.any():
            continue
        far = [q[i] for i in np.flatnonzero(ok)]
        d = np.array([Point(*p).distance(tree.geometries[tree.nearest(Point(*p))]) for p in far])
        off = float(np.quantile(d, 0.2))  # the rest of the model can lie off the map's part that we have
        if line is not None and off > NOT_THERE_FT:
            there = np.column_stack(to.transform(*points.T))
            kept = ok[of] & np.isfinite(there).all(axis=1)
            many = int(shapely.intersects(line, shapely.linestrings(there[kept], indices=np.unique(of[kept], return_inverse=True)[1])).sum())  # with their bends: a straight line from end to end can miss the river
            most = max(most, (many, int(c.code)), key=lambda x: x[0])
        # several systems of one state lie within a few feet of each other: the plain NAD83 ones, first in the list, win
        if off < best[0] - 5.0:
            best = (off, int(c.code))
    if best[0] > NOT_THERE_FT and most[0] >= 2:
        return most[1]
    if best[0] > NOT_THERE_FT:
        raise HecError("The cross sections of this model do not fall on those of FEMA's map in any coordinate system used there.")
    return best[1]


def moved(reaches: list[TheirReach], epsg: int, to_epsg: int) -> list[TheirReach]:
    from pyproj import Transformer

    to = Transformer.from_crs(epsg, to_epsg, always_xy=True)
    return [replace(r, center=None if r.center is None else np.column_stack(to.transform(*r.center.T)), sections=[replace(x, line=np.column_stack(to.transform(*x.line.T))) for x in r.sections]) for r in reaches]


def along(reaches: list[TheirReach], river: np.ndarray) -> list[tuple[float, TheirSection, np.ndarray, bool]]:
    """(distance down our river, section, where the study's own stream line crosses it, or else ours, whether the next one follows it in the file) for the sections that our river runs through, from the dam down.
    The stream on the map can miss a section or two in a loop: those between two that it crosses belong to it as well."""
    line, runs = LineString(river), []
    for r in reaches:
        at = []
        for x in r.sections:
            both = LineString(x.line).intersection(line)
            at.append(np.nan if both.is_empty else float(np.median([line.project(g.centroid) for g in getattr(both, "geoms", [both])])))
        s = np.array(at)
        have = np.flatnonzero(np.isfinite(s))
        if len(have) < 2:
            continue
        # a crossing that breaks the order (the river's line cuts through a loop) does not count
        keep = [i for k, i in enumerate(have) if (k == 0 or s[i] > s[have[:k]].max()) and (k == len(have) - 1 or s[i] < s[have[k + 1:]].max())]
        if len(keep) < 2:  # its sections run against our river: another stream that ours winds along (Trout Brook, New York)
            continue
        first, last = keep[0], keep[-1]
        chain = np.r_[0.0, np.cumsum([x.lengths[1] for x in r.sections])][:-1]
        s = np.interp(chain, chain[keep], s[keep])
        runs.append(run := [])
        for i in range(first, last + 1):
            x = r.sections[i]
            cut = LineString(x.line)
            crossing = cut.interpolate(cut.project(line.interpolate(s[i])))
            if r.center is not None and len(r.center) > 1 and not (own := cut.intersection(LineString(r.center))).is_empty:  # the map's stream winds otherwise: in Kansas two sections 104 ft apart got places 252 ft apart
                crossing = min((g.centroid for g in getattr(own, "geoms", [own])), key=crossing.distance)
            run.append((float(s[i]), i, x, np.array([crossing.x, crossing.y])))
    out = []
    for run in _one_river(runs, line):
        for (s_, i, x, p), after in zip(run, [q[1] for q in run[1:]] + [None]):
            out.append((s_, x if after == i + 1 or not x.after else replace(x, after=[]), p, after == i + 1))  # a structure needs the section below it
    out.sort(key=lambda q: q[0])
    return out


def _one_river(runs: list[list[tuple]], line: LineString) -> list[list[tuple]]:
    """Of two stretches of the study that lie beside each other along our river only one is that river. The way of the flood through a town can have a model of its own beside the creek's: in California four of its sections stood
    among the creek's, one of them right below a bridge, and HEC-RAS refused the model. The stretch that goes on further up and down is the river, unless its channel lies far off: a large river's sections reach across its
    whole valley, also over the creek that has yet to join it."""
    def off(run: list[tuple], lo: float, hi: float) -> float:  # how far its channel lies from our river there
        there = [q for q in run if lo <= q[0] <= hi] or run
        mid = lambda x: LineString(x.line).interpolate((0.5 * sum(x.banks) - x.sta[0]) / max(float(x.sta[-1] - x.sta[0]), 1e-9), normalized=True)  # noqa: E731
        return float(np.median([line.distance(mid(q[2])) for q in there]))

    runs = sorted(runs, key=lambda run: run[0][0])
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            A, B = runs[a], runs[b]
            if not A or not B or (lo := B[0][0]) > (hi := min(A[-1][0], B[-1][0])):
                continue
            x, y = off(A, lo, hi), off(B, lo, hi)
            if A[-1][0] >= B[-1][0] and x <= max(FAR_OFF_FT, 3.0 * y):  # B lies inside of A
                runs[b] = []
            elif A[-1][0] >= B[-1][0]:  # above the mouth of the creek A is a river that has not come to us yet
                runs[a] = [q for q in A if q[0] > hi]
            elif x <= y:
                runs[b] = [q for q in B if q[0] > hi]
            else:
                runs[a] = [q for q in A if q[0] < lo]
    return [run for run in runs if len(run) > 1]


def into_ground(ground, reaches: list[TheirReach]) -> float:
    """Cut the study's channel into the ground of a 2D model: from bank to bank the bed as it was surveyed at the sections, and between two of them along the stream's line, part of the one and part of the other. The
    lidar shows the water there. Ground that lies lower already stays. Returns the miles of stream."""
    miles = 0.0
    for r in reaches:
        if r.center is None or len(r.sections) < 2:
            continue
        line, at = LineString(r.center), []
        for x in r.sections:
            cut = LineString(x.line)
            both = cut.intersection(line)
            if both.is_empty:
                continue
            p = min(getattr(both, "geoms", [both]), key=lambda g: abs(x.station_at((g.centroid.x, g.centroid.y)) - sum(x.banks) / 2)).centroid
            here = float(np.clip(x.station_at((p.x, p.y)), x.banks[0] + 1.0, x.banks[1] - 1.0))
            feet = cut.length / max(float(x.sta[-1] - x.sta[0]), 1e-9)
            u = np.linspace(-1.0, 1.0, 41)
            z = np.interp(np.where(u < 0, here + u * (here - x.banks[0]), here + u * (x.banks[1] - here)), x.sta, x.z)
            at.append((line.project(p), (here - x.banks[0]) * feet, (x.banks[1] - here) * feet, z))
        at = [q for i, q in enumerate(at) if i == 0 or q[0] > max(k[0] for k in at[:i])]
        if len(at) < 2:
            continue
        s, left, right = (np.array([q[i] for q in at]) for i in range(3))
        z, u = np.array([q[3] for q in at]), np.linspace(-1.0, 1.0, 41)
        h = ground.step
        for a, b in zip(np.arange(s[0], s[-1], 500.0), [*np.arange(s[0], s[-1], 500.0)[1:], s[-1]]):
            i = slice(max(int(np.searchsorted(s, a, side="right")) - 1, 0), int(np.searchsorted(s, b)) + 1)
            wide = float(max(left[i].max(), right[i].max()))  # there: in a lake the study's channel can be half a mile wide
            piece = np.array([line.interpolate(k).coords[0] for k in np.arange(a, b + h, h)])
            c0, c1 = (int(np.clip((v - ground.x0) / h, 0, ground.z.shape[1])) for v in (piece[:, 0].min() - wide, piece[:, 0].max() + wide))
            r0, r1 = (int(np.clip((ground.y1 - v) / h, 0, ground.z.shape[0])) for v in (piece[:, 1].max() + wide, piece[:, 1].min() - wide))
            if c1 <= c0 or r1 <= r0:
                continue
            X, Y = np.meshgrid(ground.x0 + (np.arange(c0, c1) + 0.5) * h, ground.y1 - (np.arange(r0, r1) + 0.5) * h)
            from_, near = max(a - 2.0 * wide, 0.0), substring(line, max(a - 2.0 * wide, 0.0), min(b + 2.0 * wide, line.length))  # the whole line would take minutes
            shapely.prepare(near)
            close = shapely.dwithin(near, shapely.points(X, Y), wide)
            X, Y, spots = X[close], Y[close], np.argwhere(close) + (r0, c0)
            pts = shapely.points(X, Y)
            k = shapely.line_locate_point(near, pts)
            d = shapely.distance(near, pts)
            p, q = shapely.line_interpolate_point(near, np.maximum(k - 1.0, 0.0)), shapely.line_interpolate_point(near, np.minimum(k + 1.0, near.length))
            k = k + from_
            side = np.sign((shapely.get_x(q) - shapely.get_x(p)) * (Y - shapely.get_y(p)) - (shapely.get_y(q) - shapely.get_y(p)) * (X - shapely.get_x(p)))  # +: left of the stream
            v = np.where(side > 0, -d / np.interp(k, s, left), d / np.interp(k, s, right))
            ok = (np.abs(v) <= 1.0) & (k >= max(a, s[0])) & (k <= b) & (k < s[-1])
            if not ok.any():
                continue
            i = np.clip(np.searchsorted(s, k[ok], side="right") - 1, 0, len(s) - 2)
            f = (k[ok] - s[i]) / (s[i + 1] - s[i])
            j = np.clip((v[ok] + 1.0) / 2.0 * 40.0, 0, 40)
            j0 = np.minimum(j.astype(int), 39)
            w = j - j0
            bed = (1 - f) * ((1 - w) * z[i, j0] + w * z[i, j0 + 1]) + f * ((1 - w) * z[i + 1, j0] + w * z[i + 1, j0 + 1])
            at_ = tuple(spots[ok].T)
            ground.z[at_] = np.fmin(ground.z[at_], bed)
        miles += (s[-1] - s[0]) / FT_PER_MI
    return miles


def opening(x: TheirSection, block: list[str]) -> Optional[dict]:
    """A bridge or a group of culverts of the study, as the parts of a structure that OpenEAP puts into its 2D model (roads.Way). Levels are on the study's datum. A bridge becomes a rectangle with
    the area that the study leaves open under its deck, from the bed up. None where the lines tell of neither."""
    pipes = []
    for y in block:
        if y.startswith(("Culvert=", "Multiple Barrel Culv=")):
            v = [q.strip() for q in y.split("=", 1)[1].split(",")]
            many = 1 if y.startswith("Culvert=") else int(v[11])
            down = v[11] if y.startswith("Culvert=") else v[10]  # one barrel has its station between the two bottoms
            shape = int(v[0])
            kind = next((k for k, c in CULVERTS.items() if c["shape"] == shape and (shape != 1 or (float(v[4]) > 0.018) == (k == "metal_pipe"))), "box")
            tall = float(v[1])
            pipes.append({"kind": kind, "count": many, "height_ft": tall, "width_ft": float(v[2] or tall) if shape != 1 else tall, "length_ft": float(v[3]), "n": float(v[4]), "loss": float(v[5]),
                          "bottom_ft": float(v[9]), "down_ft": float(down)})
    if (rows := their_roads.deck(block)) is None or len(rows[1][0]) < 2:
        return None
    head, (st, hi, lo), _ = rows
    wide = float(head[1] or 30.0)

    def road(mid: float) -> list[tuple[float, float]]:  # its top beside the opening: (feet from the middle, + to the right; level)
        ok = np.isfinite(hi)
        k = np.arange(-ROAD_FT, ROAD_FT + 1.0, 10.0)
        k = k[(mid + k >= st[0]) & (mid + k <= st[-1])]
        return [(float(a), round(float(b), 2)) for a, b in zip(k, np.interp(mid + k, st[ok], hi[ok]))]

    if pipes:
        big = max(pipes, key=lambda q: q["count"] * q["width_ft"] * q["height_ft"])
        area = sum(q["count"] * q["width_ft"] * q["height_ft"] for q in pipes)
        return {**big, "count": max(round(area / (big["width_ft"] * big["height_ft"])), 1), "road": road(sum(x.banks) / 2)}
    u = np.unique(np.r_[np.linspace(st[0], st[-1], 4000), x.sta[(x.sta >= st[0]) & (x.sta <= st[-1])]])
    ground = np.interp(u, x.sta, x.z)
    under = np.interp(u, st, np.where(np.isfinite(lo), lo, NO_GROUND))
    free = np.clip(under - ground, 0.0, None)
    free[free < 0.3] = 0.0
    if not free.any():
        return None
    step = np.gradient(u)
    area = float((free * step).sum())
    chord, bed = float((under * free * step).sum() / area), float(ground[free > 0].min())
    if chord - bed < 1.0:
        return None
    pier = [_numbers([y], 8, 1)[0] for i, y in enumerate(block) if i and block[i - 1].startswith("Pier Skew") and y.strip()]
    cos = float(np.cos(np.radians(float(head[3] or 0.0))))
    return {"kind": "bridge", "width_ft": round(cos * area / (chord - bed), 1), "height_ft": round(chord - bed, 2), "chord_ft": round(chord, 2), "piers": len(pier), "pier_ft": round(float(np.mean(pier)), 1) if pier else 3.0,
            "length_ft": wide, "road": road(float((u * free * step).sum() / area))}


def _at_their_stream(road, reaches: list[TheirReach]):
    """The road with its opening where the study's stream crosses it. The channel is cut into the ground along that line, and the one on the map can pass the road some hundred feet away: there the structure would
    stand on dry ground, and the road would hold the stream."""
    if len(road.crest) < 2:
        return road
    line, old = LineString(road.crest), Point(road.at)
    met = [q for r in reaches if r.center is not None for q in shapely.get_coordinates(line.intersection(LineString(r.center)))]
    if not met:
        return road
    q = min(met, key=lambda q: old.distance(Point(q)))
    return replace(road, at=(float(q[0]), float(q[1])), mid=int(np.argmin(np.hypot(*(np.array(road.crest) - q).T))))


def _on_their_road(road, up: np.ndarray, down: np.ndarray) -> tuple[float, float]:
    """How far to the left (below 0) and to the right of its opening the lidar's bank runs where the study has its road: between the study's sections above and below it."""
    if len(road.crest) < 2:
        return -ROAD_FT, ROAD_FT
    line, strip = LineString(road.crest), shapely.make_valid(Polygon([*up, *down[::-1]])).buffer(BESIDE_FT)
    at, out = line.project(Point(road.at)), []
    for side in (-1, 1):
        k = side * np.arange(0.0, ROAD_FT + 1.0, 10.0)
        gone = ~shapely.covers(strip, shapely.line_interpolate_point(line, np.clip(at + k, 0.0, line.length)))
        out.append(float(k[max(int(np.argmax(gone)) - 1, 0)] if gone.any() else k[-1]))
    return out[0], out[1]


def crossings(ways: list, reaches: list[TheirReach], river: np.ndarray, off: float) -> tuple[list, list[str]]:
    """The roads of a 2D model with what the study has under them. ways: roads.Way; off: the terrain's datum over the project's. Only an open road gets its structure: a blocked one is the engineer's
    choice. Returns the ways, and notes."""
    line, there = LineString(river), []
    found = along(reaches, river)
    for (s, x, _, more), (t, y, *_) in zip(found[:-1], found[1:]):
        if more and any(int(b[0].split("=")[1].split(",")[0]) in (CULVERT, BRIDGE, MULTIPLE) for b in x.after):
            there += [(s, t, p, x.line, y.line) for b in x.after if (p := opening(x, b)) is not None]
    out, of = [], their_roads.same([float(line.project(Point(w.road.at))) for w in ways], [q[:2] for q in there], lambda i, k: ways[i].road.dam is None)
    used = set(of.values())
    for i, w in enumerate(ways):
        if w.how != "open" or i not in of:
            out.append(w)
            continue
        *_, p, up, down = there[of[i]]
        road = _at_their_stream(w.road, reaches)
        p = {k: v - off if k in ("bottom_ft", "down_ft", "chord_ft") else [(a, z - off) for a, z in v] if k == "road" else v for k, v in p.items()} | {"on": _on_their_road(road, up, down)}
        out.append(replace(w, road=road, how="structure", parts=p, said=their_roads.words(p), by="FEMA's model", guesses=[], keep=False))
    miles = [round((s + t) / 2 / FT_PER_MI, 2) for i, (s, t, *_) in enumerate(there) if i not in used]
    return out, [f"FEMA's model has {len(miles)} more crossing{'s' if len(miles) > 1 else ''} where the lidar shows no road bank, at mile {', '.join(f'{m:g}' for m in miles)}. This model leaves "
                 f"{'them' if len(miles) > 1 else 'it'} out."] if miles else []


def _number(rs: str) -> float:
    m = re.search(r"[\d.]+", rs)
    return float(m[0]) if m else np.nan


def _sill(block: list[str]) -> Optional[np.ndarray]:
    """(station, level) along the top of a low dam or weir across the stream."""
    at = next((i for i, x in enumerate(block) if x.startswith("#Inline Weir SE=")), None)
    if at is None or not (n := int(block[at].split("=")[1].split()[0])):
        return None
    v = np.array(_numbers(block[at + 1:], 8, 2 * n)).reshape(-1, 2)
    v = v[np.isfinite(v).all(axis=1)]
    return v if len(v) > 1 else None


def low_dams(ground, reaches: list[TheirReach], river: np.ndarray, off: float) -> tuple[list, list[str]]:
    """The low dams across the study's stream, for a 2D model: each as a ridge in the ground (after into_ground) and as a road that the water runs over (roads.Way), so that the cells line up along it. The
    lidar rarely shows them, and without them the stream above stands several feet too low. Those with gates stay out. Returns the roads, and notes."""
    from .roads import Road, Way

    out, gated, way = [], 0, LineString(river)
    centers = [(r, LineString(r.center)) for r in reaches if r.center is not None]
    for (s, x, p, more), (t, y, q, _) in zip(found := along(reaches, river), found[1:]):
        for b in x.after if more else ():
            if int(b[0].split("=")[1].split(",")[0]) != INLINE or (top := _sill(b)) is None:
                continue
            if any(k.startswith("IW Gate Name") for k in b):
                gated += 1
                continue
            center = next((ln for r, ln in centers if any(k is x for k in r.sections)), way)
            both = [center.project(LineString(k.line).intersection(center).centroid) if LineString(k.line).intersects(center) else center.project(Point(c)) for k, c in ((x, p), (y, q))]
            a, own, c = (_number(k) for k in (x.rs, b[0].split(",")[1], y.rs))
            f = float(np.clip((a - own) / (a - c), 0.05, 0.95)) if a > own > c else 0.5  # how far below the upper section it stands
            old, new = (np.array(center.interpolate(k).coords[0]) for k in (both[0], both[0] + f * (both[1] - both[0])))
            cut = LineString(x.line + (new - old))
            u = np.clip((top[:, 0] - x.sta[0]) / max(x.sta[-1] - x.sta[0], 1e-9), 0, 1) * cut.length
            d = np.arange(u[0], u[-1], 10.0)
            if len(d) < 3:
                continue
            crest = shapely.get_coordinates(shapely.line_interpolate_point(cut, d))
            _ridge(ground, crest, np.interp(d, u, top[:, 1]))
            mid, low = int(np.argmin(np.hypot(*(crest - new).T))), float(top[:, 1].min())
            z = np.interp(d, u, top[:, 1])
            road = Road(f"low_dam_{len(out) + 1}", f"Low dam {len(out) + 1}", "weir", s + f * (t - s), (float(crest[mid][0]), float(crest[mid][1])), 0.0, max(float(z[mid]) - float(x.z.min()), 1.0), float(z[mid]) - off,
                        float(y.z.min()) - off, over=low - off, crest=[(float(a), float(b)) for a, b in crest], mid=mid)
            out.append(Way(road, "open", 0.0, said="low dam across the stream", by="FEMA's model"))
    notes = [f"{len(out)} low dam{'s' if len(out) > 1 else ''} across the stream from FEMA's model, at mile {', '.join(f'{w.road.mile:g}' for w in out)}."] if out else []
    return out, notes + ([f"FEMA's model has {gated} low dam{'s' if gated > 1 else ''} with gates across the stream. This model leaves {'them' if gated > 1 else 'it'} out."] if gated else [])


def _ridge(ground, line: np.ndarray, top: np.ndarray, half: float = 8.0) -> None:
    """Raise the ground to these levels along the line."""
    way, h = LineString(line), ground.step
    x0, y0, x1, y1 = way.buffer(half + h).bounds
    c0, c1 = (int(np.clip((v - ground.x0) / h, 0, ground.z.shape[1])) for v in (x0, x1))
    r0, r1 = (int(np.clip((ground.y1 - v) / h, 0, ground.z.shape[0])) for v in (y1, y0))
    if c1 <= c0 or r1 <= r0:
        return
    X, Y = np.meshgrid(ground.x0 + (np.arange(c0, c1) + 0.5) * h, ground.y1 - (np.arange(r0, r1) + 0.5) * h)
    pts = shapely.points(X, Y)
    along_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    z = np.where(shapely.distance(way, pts) <= max(half, h), np.interp(shapely.line_locate_point(way, pts), along_, top), -np.inf)
    ground.z[r0:r1, c0:c1] = np.fmax(ground.z[r0:r1, c0:c1], z)


FIRST_N, N_STEP, SLICES = 120, 0.002, 5  # the land cover's own classes are numbered below 100


def _n_between(x: TheirSection, a: float, b: float) -> float:
    """Manning's n of a section from one station to another, by the width it holds for."""
    at = np.array([q for q, _ in x.n] + [np.inf])
    wide = np.clip(np.minimum(at[1:], b) - np.maximum(np.r_[-np.inf, at[1:-1]], a), 0.0, None)
    return float(np.average([n for _, n in x.n], weights=wide)) if wide.sum() > 0 else x.n[-1][1]


def roughness_into(cover: np.ndarray, x0: float, y1: float, step: float, reaches: list[TheirReach]) -> tuple[np.ndarray, list[tuple[int, str, float]]]:
    """The study's Manning's n over the land cover of a 2D model, from its first section to its last: beside the stream in strips between two sections, and from bank to bank along the stream's line.
    Its overbanks can be mown ground inside a levee where the land cover says woods. Returns the classes and the new rows of their table."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    beside_, stream = [], []
    code = lambda n: FIRST_N + int(np.clip(round((n - 0.01) / N_STEP), 0, 254 - FIRST_N))  # noqa: E731
    for r in reaches:
        rows = [x for x in r.sections if x.n and x.banks[1] > x.banks[0]]
        center = LineString(r.center) if r.center is not None else None
        for x, y in zip(rows[:-1], rows[1:]):
            lines = [(LineString(k.line), k) for k in (x, y)]
            at = lambda ln, k, sta: ln.interpolate(float(np.clip((sta - k.sta[0]) / max(k.sta[-1] - k.sta[0], 1e-9), 0, 1)), normalized=True).coords[0]  # noqa: E731
            for ends in (lambda k: (k.sta[0], k.banks[0]), lambda k: (k.banks[1], k.sta[-1])):
                for i in range(SLICES):
                    q, n = [], []
                    for ln, k in lines:
                        lo, hi = ends(k)
                        a, b = (lo + (hi - lo) * f / SLICES for f in (i, i + 1))
                        q.append((at(ln, k, a), at(ln, k, b)))
                        n.append(_n_between(k, a, b))
                    strip = shapely.convex_hull(shapely.multipoints([*q[0], *q[1]]))  # two sections can cross outside the stream
                    if strip.geom_type == "Polygon":
                        beside_.append((strip, code(sum(n) / 2)))
            # where the stream winds away from the straight way between two sections, that ground is like the overbank beside it
            between = shapely.convex_hull(shapely.multipoints([at(ln, k, b) for ln, k in lines for b in k.banks]))
            if between.geom_type == "Polygon":
                beside_.append((between, code(sum(_n_between(k, k.sta[0], k.banks[0]) + _n_between(k, k.banks[1], k.sta[-1]) for _, k in lines) / 4)))
            n = sum(_n_between(k, *k.banks) for _, k in lines) / 2
            wide = sum(LineString([at(ln, k, k.banks[0]), at(ln, k, k.banks[1])]).length for ln, k in lines) / 2
            s = sorted(center.project(center.intersection(ln).centroid) for ln, _ in lines if center.intersects(ln)) if center is not None else []
            mid = substring(center, *s) if len(s) == 2 and s[1] > s[0] else LineString([at(ln, k, sum(k.banks) / 2) for ln, k in lines])
            stream.append((mid.buffer(max(wide, step) / 2), code(n)))
    if not stream:
        return cover, []
    out = rasterize([*beside_, *stream], out=cover.astype("uint8").copy(), transform=from_origin(x0, y1, step, step))
    return out, [(int(k), f"FEMA's model, n {0.01 + (k - FIRST_N) * N_STEP:.3f}", round(0.01 + (k - FIRST_N) * N_STEP, 3)) for k in np.unique(out) if k >= FIRST_N]


def channel_n(reaches: list[TheirReach]) -> Optional[float]:
    """The study's usual roughness between the banks."""
    n = [v for r in reaches for x in r.sections for a, v in x.n if x.banks[0] - 0.1 <= a < x.banks[1] - 0.1]
    return round(float(np.median(n)), 3) if n else None


def _past(x: TheirSection, end: int, up_to: float, ground: Callable[[np.ndarray], np.ndarray], turn: float = 0.0) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """The lidar's ground past an end of the section (0 or -1) until it stands above up_to, turned by so many degrees from the section's own direction: (the end, the direction outward, distances, levels). None where the section needs no more, or there is none."""
    if x.z[end] >= up_to:
        return None
    p, q = x.line[end], x.line[1 if end == 0 else -2]
    out = (p - q) / max(np.hypot(*(p - q)), 1e-9)
    c, k = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    out = np.array([c * out[0] - k * out[1], k * out[0] + c * out[1]])
    d = np.r_[1.0, np.arange(OUTWARD_STEP_FT, OUTWARD_FT + 1.0, OUTWARD_STEP_FT)]
    g = np.asarray(ground(p + d[:, None] * out), float)
    bad = np.flatnonzero(~np.isfinite(g) | (g < NO_GROUND))
    high = np.flatnonzero(g >= up_to)
    stop = min(high[0] + 1 if len(high) else len(d), bad[0] if len(bad) else len(d))
    return (p, out, d[:stop], g[:stop]) if stop >= 2 else None


def _shorten(x: Section, others: list[LineString]) -> bool:
    """End one of our own sections short of the study's that it crosses, but never inside its channel. Whether it did."""
    cut, lo, hi = LineString(x.line), 0.0, float(x.sta[-1])
    for q in others:
        for p in shapely.get_coordinates(cut.intersection(q)):
            d = float(cut.project(Point(*p))) * float(x.sta[-1]) / cut.length
            lo, hi = (max(lo, d + SHORT_OF_FT), hi) if d < x.mid else (lo, min(hi, d - SHORT_OF_FT))
    if (lo, hi) == (0.0, float(x.sta[-1])) or lo >= x.banks[0] or hi <= x.banks[1]:
        return False
    lo, hi = math.ceil(lo * 10) / 10, math.floor(hi * 10) / 10  # HEC-RAS wants the banks among the points of the ground, and the file has one decimal
    ends = [cut.interpolate(d / float(x.sta[-1]), normalized=True) for d in (lo, hi)]
    inside = (x.sta > lo) & (x.sta < hi)
    z = np.r_[np.interp(lo, x.sta, x.z), x.z[inside], np.interp(hi, x.sta, x.z)]
    x.sta, x.z, x.line = np.round(np.r_[lo, x.sta[inside], hi] - lo, 1), z, np.array([[p.x, p.y] for p in ends])
    x.n = [(round(max(a - lo, 0.0), 1), v) for k, (a, v) in enumerate(x.n) if a < hi and (k + 1 == len(x.n) or x.n[k + 1][0] > lo)]
    x.ineffective = [(round(max(a - lo, 0.0), 1), round(min(b, hi) - lo, 1), level) for a, b, level in x.ineffective if a < hi and b > lo]
    x.mid, x.banks = x.mid - lo, (round(x.banks[0] - lo, 1), round(x.banks[1] - lo, 1))
    return True


def _room(sections: list[TheirSection], up_to: Sequence[float], ground: Callable[[np.ndarray], np.ndarray], ours: Sequence[LineString] = ()) -> tuple[np.ndarray, np.ndarray]:
    """(how far each section may go on past its first and its last point, by how many degrees it turns there) for `_outward`, up to the levels up_to, so that it ends short of the others, as ras1d.short_of_crossing does
    with our own. The study's sections cross nowhere. Made longer without a look at each other 92 pairs of 108 did in Kansas, and the ground between them held a flood twice. One that another stops before it finds
    high ground turns as little as it needs to get there, or else to where its end stands highest: only stopped, half of the sections in Kansas ended inside the flood. ours: the lines of our own sections above them."""
    most, turns = np.full((len(sections), 2), math.inf), np.zeros((len(sections), 2))
    ends = [(i, k) for i, w in enumerate(up_to) for k, end in enumerate((0, -1)) if _past(sections[i], end, w, ground) is not None]
    lines, ways = [*(LineString(x.line) for x in sections), *ours], {}
    tree = shapely.STRtree(lines)

    def way(i: int, k: int, turn: float) -> Optional[tuple[float, float, Optional[LineString], bool]]:
        """(how far it is free, the ground's level there, the line, whether another section stops it)"""
        if (q := _past(sections[i], (0, -1)[k], up_to[i], ground, turn)) is None:
            return None
        p, out, d, g = q
        line, free = LineString([p + 0.1 * out, p + d[-1] * out]), math.inf
        met = [lines[j] for j in tree.query(line, predicate="intersects")] + [o for (j, _), o in ways.items() if j != i and o is not None and o.intersects(line)]
        if met:
            free = max(min(Point(*p).distance(line.intersection(o)) for o in met) - SHORT_OF_FT, 0.0)
        near = d <= free
        if near.sum() < 2:
            return 0.0, float(sections[i].z[(0, -1)[k]]), None, True
        return free, float(g[near][-1]), LineString([p + 0.1 * out, p + d[near][-1] * out]), bool(met)

    straight = {q: way(*q, 0.0) for q in ends}
    for i, k in sorted(ends, key=lambda q: straight[q][2].length if straight[q] and straight[q][2] is not None else 0.0):  # the short ones first: they have the least choice
        best = None
        for turn in BENDS_DEG:
            if (q := way(i, k, turn)) is None:
                continue
            high = min(q[1], up_to[i])
            if best is None or high > best[0] + 0.5:
                best = high, turn, q
            if high >= up_to[i]:
                break
        if best is not None:
            _, turns[i, k], (most[i, k], _, ways[i, k], _) = best
    return most, turns


def _thinner(x: TheirSection, most: int) -> TheirSection:
    """The section with its ground in no more than so many points. A study can use all 500 that HEC-RAS takes, and then nothing goes on past its ends: below a dam in Iowa 15 sections of 38 ended up to 19 ft under water.
    The points go that change the ground least, and none at an end or a bank."""
    at = sorted({0, *(int(np.abs(x.sta - q).argmin()) for q in x.banks), len(x.sta) - 1})
    parts, tol = [LineString(np.column_stack([x.sta[a:b + 1], x.z[a:b + 1]])) for a, b in zip(at, at[1:])], 0.01
    sta, z = x.sta, x.z
    while len(sta) > max(most, 20):
        sta, z = np.array([[x.sta[0], x.z[0]], *(q for part in parts for q in part.simplify(tol).coords[1:])]).T
        tol *= 1.3
    return x if sta is x.sta else replace(x, sta=sta, z=z)


def _outward(x: TheirSection, up_to: float, shut: float, ground: Callable[[np.ndarray], np.ndarray], most: Sequence[float] = (math.inf, math.inf), turns: Sequence[float] = (0.0, 0.0)) -> TheirSection:
    """The section with its ends going on in the lidar until the ground there stands above up_to. The study's model has a wall at the end, often on a levee: lower ground past it stays shut up to the height of that
    end and to `shut`, the level of the study's 100-year flood, which would otherwise find room there that the study does not give it. most, turns: how far the first and the last end may go, and how they turn (`_room`)."""
    points = x.room()
    on = [(end, past) for end in (0, -1) if (past := _past(x, end, up_to, ground, turns[end])) is not None and (past[2] <= most[end]).sum() >= 2]
    x = _thinner(x, points - ROOM_POINTS * len(on)) if on else x
    line, sta, z, n = x.line, x.sta, x.z, list(x.n)  # a value of its own for the new ground: HEC-RAS then counts its shallow water by itself, and not with one mean depth for the whole overbank
    for k, (end, (p, out, d, g)) in enumerate(on):
        near = d <= most[end]
        d, g = d[near], np.maximum(g[near], max(z[end], shut + SHUT_OVER_FT))
        tip = p + d[-1] * out
        few = (points - len(sta)) // (len(on) - k)
        if few < 2:
            continue
        tol = 0.1
        while len(rows := simple(d, g, tol)) > few:
            tol *= 1.5
        d, g = np.array(rows).T
        if end == 0:
            line, sta, z = np.vstack([tip, line]), np.r_[sta[0] - d[::-1], sta], np.r_[g[::-1], z]
            n = [(float(sta[0]), n[0][1]), *n]
        else:
            line, sta, z, n = np.vstack([line, tip]), np.r_[sta, sta[-1] + d], np.r_[z, g], [*n, (float(sta[-1]), n[-1][1])]
    return replace(x, line=line, sta=sta, z=z, n=n if len(n) <= MAX_N else [(float(sta[0]), x.n[0][1]), *x.n[1:]])


def _to_the_ends(lines: list[str], above: TheirSection, below: TheirSection) -> list[str]:
    """A structure of the study between two sections that have become longer. With several openings under one road each has its part of the sections, and the first and the last part begin and end where the sections do
    (HEC-RAS User's Manual, Multiple Bridge/Culvert Openings), else the water past the study's ends belongs to none of them."""
    out, at = list(lines), [i for i, x in enumerate(lines) if x.startswith(SHARED)]
    for i, side in [(i, 0) for i in at[:1]] + [(i, 1) for i in at[-1:]]:
        v = out[i][len(SHARED):].split(",")  # its kind, then from and to on the section above and on the one below
        for k, x in ((1 + side, above), (3 + side, below)):
            v[k] = f"{max(float(v[k]), float(x.sta[-1])) if side else min(float(v[k]), float(x.sta[0])):.2f}".rstrip("0").rstrip(".")
        out[i] = SHARED + ",".join(v)
    return out


def beside(lines: list[str]) -> set[str]:
    """The river stations of the sections that a structure along the bank stands beside."""
    return {x.split("=")[1].split(",")[0].strip() for x in lines if x.startswith(HEADWATER)}


def _as_ours(s: float, x: TheirSection, at: np.ndarray, end: float) -> Section:
    lo = float(x.sta[0])
    mid = float(np.clip(x.station_at(at), *x.banks))
    n = [(max(a - lo, 0.0), v) for a, v in x.n]
    return Section(s, "", x.line, mid - lo, x.sta - lo, x.z, (x.banks[0] - lo, x.banks[1] - lo), n, x.lengths, theirs=x)


def odd_lengths(reaches: list[TheirReach], river: np.ndarray) -> list[dict]:
    """The study's sections along our river with a length beside the channel that is many times the channel's. Of 12,327 sections at 77 dams seven have one. Right below a railroad in Colorado it is 4,299 ft beside a channel of 323 ft, where the
    ground has room for about 500 ft, and that alone holds FEMA's level above the railroad up by almost 4 ft."""
    return [{"river_mile": round(s / 5280.0, 3), "xs": x.rs, "beside_ft": far, "channel_ft": x.lengths[1]} for s, x, *_ in along(reaches, river) if (far := max(x.lengths[0], x.lengths[2])) > max(ODD * x.lengths[1], ODD_FT) and x.lengths[1] > 0]


def _beside_channel(a: Section, b: Section, side: int) -> float:
    """ras1d.beside_channel for sections whose lines bend: the ground between the two beside the channel, divided by their mean width there."""
    wide, lines = [], []
    for x in (a, b):
        t = (0.0, x.banks[0]) if side == 0 else (x.banks[1], float(x.sta[-1]))
        wide.append(t[1] - t[0])
        lines.append(shapely.get_coordinates(substring(LineString(x.line), t[0] / float(x.sta[-1]), t[1] / float(x.sta[-1]), normalized=True)))
    ring = np.vstack([lines[0], lines[1][::-1]])
    return float(shapely.make_valid(shapely.Polygon(ring)).area) / max(sum(wide) / 2, 1e-9) if sum(wide) > 2.0 and len(ring) > 2 else math.nan


def _fit(out: list[Section], at: list[np.ndarray]) -> None:
    """The lengths beside the channel for the flood of a dam failure (at: where the stream crosses each section). The study needs its own for the friction of steady floods only. Of a flood that comes and goes HEC-RAS multiplies
    them with the flow areas, and that is what the valley holds of it. In Kansas the model held 39% more than the ground has room for once its sections were longer. Below three dams with sections as FEMA drew them it was 17, 21 and
    57%, because there FEMA took nearly the winding channel's length for the straight way over the plain. At a structure the study's stay: it has to fit between its sections."""
    for a, b, p, q in zip(out[:-1], out[1:], at[:-1], at[1:]):
        if a.theirs is not None and (a.theirs.after or a.theirs.aside or a.theirs.closed):
            continue
        ch = a.lengths[1]
        least = LEAST_BESIDE * min(ch, float(np.hypot(*(q - p))))  # over the plain the flood takes the short way across a loop
        a.lengths = tuple(ch if k == 1 or not math.isfinite(far := _beside_channel(a, b, k // 2)) else round(max(far, least, 1.0), 1) for k in range(3))


def _way(a: Section, b: Section, along_ft: float) -> float:
    """How far the water runs from our own last section to the study's first one, or from one of its rivers into the next: along the map's stream, but no shorter than the straight way from channel to channel. The map's stream can pass
    both beside their channels, and cut the corner where two rivers meet."""
    return round(max(along_ft, float(np.hypot(*(b.at - a.at)))), 1)


def _go_on(sc, last: float, lines: list[LineString], water=None) -> list[Section]:
    """Our own sections below the study's last one (last: its distance down the river), for a model that has to reach further than the study. lines: the study's sections, which ours must not cross."""
    rest, beside_road = [x for x in sc.valley if x.s >= last + APART_FT], {id(x) for k in sc.nodes for x in (k.up, k.down)}
    cut = {id(x) for x in rest if id(x) not in beside_road and len(x.line) == 2 and _shorten(x, lines)}
    across = [i for i, x in enumerate(rest) if any(LineString(x.line).intersects(q) for q in lines)]
    rest, lower = rest[across[-1] + 1:] if across else rest, {id(k.down) for k in sc.nodes}
    while rest and (id(rest[0]) in lower  # its road stood across the end of the study's model
                    or water is not None and id(rest[0]) in cut and min(rest[0].z[0], rest[0].z[-1]) < float(water.at([rest[0].s])[0])):  # what is left of it would stand in the flood like a wall
        rest.pop(0)
    return rest if len(rest) > 2 else []


def _weir_top(lines: list[str]) -> float:
    """The middle level of the crest of a structure across the river in the study's model. NaN: it has none of its own."""
    i = next((k for k, y in enumerate(lines) if y.startswith("#Inline Weir SE=")), None)
    return math.nan if i is None else float(np.median(_numbers(lines[i + 1:], 8, 2 * int(lines[i].split("=")[1]))[1::2]))


def _below_their_dam(take: list[tuple], bed: float, crest: float) -> int:
    """How many of the study's first sections (take: as `along` gives them) stand in the lake, on the dam or on its face. FEMA's model can hold the dam itself, a little further down than ours. In South Carolina ours failed
    100 ft above a second one of the same height, and HEC-RAS went unstable. bed, crest: of our dam."""
    out, high = 0, max(0.25 * (crest - bed), 6.0)
    for i, (s, x, _, _) in enumerate(take):
        if s > AT_THE_DAM_FT:
            break
        if any(_weir_top(k) > bed + 0.5 * (crest - bed) for k in x.after) or i == out and float(x.z[(x.sta >= x.banks[0]) & (x.sta <= x.banks[1])].min()) > bed + high:
            out = i + 1
    return out


def _idle_weirs(take: list[tuple]) -> tuple[list[tuple], list[float]]:
    """The sections (as `along` gives them) without the weirs that hold nothing back: those whose whole crest lies no higher than the bed of the section below. Such a weir is drowned from the first drop on. FEMA's steady
    flood does not mind it. In Arkansas HEC-RAS sent up to 3,000 cfs backwards over one with a dam's flood, up to a level 4 ft higher, and lost the solution; without it the same flood ran through. Returns where they stood, too."""
    out, at = [], []
    for (s, x, p, on), below in zip(take, [*(q[1] for q in take[1:]), None]):
        idle = [k for k in x.after if on and below is not None and their_roads.kind(k) == INLINE and not any(y.startswith("IW Gate Name") for y in k)
                and (top := _sill(k)) is not None and top[:, 1].max() <= below.z.min() + IDLE_FT]
        if idle:
            at.append(s / FT_PER_MI)
            x = replace(x, after=[k for k in x.after if all(k is not q for q in idle)])
        out.append((s, x, p, on))
    return out, at


def _about(take: list[tuple], flow: Callable[[float], float], longer: Callable[[list, Sequence[float]], list], slope: float, sea: Optional[float]) -> Water:
    """About how high a flood stands at the study's sections, for a first look at it, by steady flow through them: once as they are, and once more with ends that go on in the lidar as far as that asks for (longer). In the first look they
    used to end where the study's do. Below a dam in Kentucky the flood of its failure climbed between those ends as between two walls, 13 ft above them in half an hour, and HEC-RAS lost its solution with every way of computing."""
    def stands(rows: list) -> np.ndarray:
        x = [_as_ours(s, q, at, rows[-1][0] + 1.0) for s, q, at, _ in rows]
        for p, q in zip(x, x[1:]):
            p.lengths = (max(q.s - p.s, 1.0),) * 3
        return low_water(x, flow, slope, DEEP_FT, sea=sea)

    return Water(np.array([q[0] for q in take]), stands(longer(take, stands(take) + OVER_FT)))


def splice(b, reaches: list[TheirReach], to, level: Callable[[float], Optional[float]], water=None, further: bool = False, weirs: Collection[str] = (), flow: Optional[Callable[[float], float]] = None,
           used: bool = False, flows: Mapping[int, float] = MappingProxyType({}), calm: Callable[[float], bool] = lambda s: False, fit: bool = True, given: bool = False, published: Sequence[float] = (), stood: Sequence[Sequence] = ()) -> list[TheirSection]:
    """Put the study's sections into the 1D model b (ras_scene.Built), in place of our own from the study's first one on. Returns them. level: of the study's 100-year flood at a distance down the river; water: ras1d.Water of a first run;
    further: for the project's own floods, not for the comparison with the study's levels. Our own sections go on where the study's end too early: FEMA's models end where FEMA's map does, below some dams after a mile, and
    an EAP needs the river as far as the flood is a danger. And at each road stands what the list of roads says (their_roads.py). weirs: as in ras1d._nodes. flow: without water, the largest flow of the flood at a distance down the river, see _about.
    used: a comparison with the lengths beside the channel and the roughness that the flood of a dam failure has (_fit, their_friction.py). Else one has the study's own. flows: how much the study's flood is at its sections (discharges); calm: whether
    ground without flow is to carry only the water above its rim at this distance down the river (TheirSection.above_rims). fit: False where lengths and roughness stay as they are in a dam failure, too (fits). given: a model of the user's own;
    published: the distances down the river for which the study has a level itself, level draws lines between them; stood: what `stood` gives."""
    sc = b.scene
    ours, end = sc.valley, float(sc.valley[-1].s)
    first = ours[1].s if len(ours) > 1 and ours[1].behind else ours[0].s  # the section below the dam stays ours, with the one close behind it
    take = [q for q in along(reaches, b.river) if first + APART_FT <= q[0] <= end + 1.0]
    take = take[(on_it := _below_their_dam(take, ours[0].bed, float(np.median([z for _, z in sc.dam_profile])))):]
    take, idle = _idle_weirs(take)
    rest = _go_on(sc, take[-1][0], [LineString(q[1].line) for q in take], water) if further and len(take) >= 3 and end - take[-1][0] > GO_ON_FT else []
    if rest:  # a structure between its last section and one that the project does not reach has no place
        s, x, at, _ = take[-1]
        take[-1] = (s, replace(x, after=[], aside=[]), at, True)
    while len(take) > 3 and take[-2][1].after and not rest:  # HEC-RAS wants two sections below a bridge
        take.pop()
    if len(take) < 3:
        raise HecError("Fewer than three cross sections of FEMA's model stand on the river that this project models.")
    start = take[0][0]
    ends_at_road = {id(k.up) for k in sc.nodes if k.down.s > start - APART_FT}
    keep = [x for x in ours if x.s <= start - APART_FT]
    while len(keep) > 1 and id(keep[-1]) in ends_at_road:  # not a road with its lower side gone
        keep.pop()
    if not keep:
        raise HecError("No cross section of our own is left below the dam.")
    ours_again, own_roads, here, others = rest[0].s if rest else math.inf, [k for k in sc.nodes if any(k.up is x for x in [*keep[:-1], *rest])], [], []
    if further:
        take, here, others = their_roads.matched([q for q in b.crests if start - SAME_ROAD_FT < q[0].road.s < min(ours_again, end) and all(k.way is not q[0] for k in own_roads)], take)
        _no_dam_fails(here, start, ours_again)
    beside_road = {id(x) for k in sc.nodes for x in (k.up, k.down)}  # a road's section belongs to its whole bank
    cut = {id(x) for x in keep if id(x) not in beside_road and len(x.line) == 2 and _shorten(x, [LineString(q[1].line) for q in take])}

    def longer(rows: list, tops: Sequence[float]) -> list:
        room, turns = _room([q[1] for q in rows], tops, b.ground.at, [LineString(x.line) for x in keep + rest])
        return [(s, _outward(x, w, level(s) or NO_GROUND, b.ground.at, most, turn), at, on) for (s, x, at, on), w, most, turn in zip(rows, tops, room, turns)]

    if water is None and flow is not None:
        water = _about(take, flow, longer, sc.outlet_slope, None if rest else sc.outlet_level)
    if water is not None:
        least = 2 if len(ours) > 1 and ours[1].behind else 1  # without the one close behind it the water right below the dam stood 2.5 ft too high in Kansas, see ras1d.close_behind
        while len(keep) > least and id(keep[-1]) in cut and id(keep[-1]) not in beside_road and min(keep[-1].z[0], keep[-1].z[-1]) < float(water.at([keep[-1].s])[0]):  # its rest would stand in the flood like a wall
            keep.pop()
        take = longer(take, [float(w) + OVER_FT for w in water.at([q[0] for q in take])])
    new = [_as_ours(s, x, at, end) for s, x, at, _ in take]
    for i, ((s, _, _, on), x) in enumerate(zip(take[:-1], new[:-1])):
        if not on:  # from one river of the study into the next: no file has that length
            x.lengths = (max(_way(x, new[i + 1], take[i + 1][0] - s), 1.0),) * 3
    keep[-1].lengths = (_way(keep[-1], new[0], start - keep[-1].s),) * 3
    new[-1].lengths = (_way(new[-1], rest[0], rest[0].s - new[-1].s),) * 3 if rest else (0.0, 0.0, 0.0)
    row, at = [keep[-1], *new, *rest[:1]], {id(x): q[2] for x, q in zip(new, take)}
    of = {id(x.theirs.body): x for x in new}  # by the lines that they have here: a section whose ground is made calm gets other ones
    for x in new:
        x.theirs.known = _near(stood, x.s)
    if further or used:
        was, named = [x.lengths for x in row], {id(x): flows.get(i) for i, x in of.items()}
        for x in new:
            if calm(x.s):
                x.theirs = x.theirs.above_rims()
            elif any(their_roads.kind(k) == their_roads.INLINE for k in x.theirs.after):
                x.theirs = beside_a_weir(x.theirs)
        if fit:
            _fit(row, [at.get(id(x), x.at) for x in row])
            row, was = their_roads.close_behind(row, was, at, [r.way.road.s for r in here if r.shut])
            their_friction.kept(row, was, level, lambda x: named.get(id(x)), published, lambda x: x.theirs.known)
    stand, reach = [], (lambda s: -math.inf) if water is None else (lambda s: float(water.at([s])[0]) + OVER_FT)
    # those in place of a crossing of the study come first: a second road between the same two sections has no room beside it
    for r in sorted((r for r in here if r.shut and (r.block is not None or r.way.road.s > keep[-1].s)), key=lambda r: r.block is None):
        x = None if r.block is None else of[id(r.above.body)]
        if (k := their_roads.stand(b, r, row, [*own_roads, *stand], sc.river_line if b.channel is None else b.channel, weirs, x, reach)) is not None:
            stand.append(k)
            if k.up.theirs is not None:
                k.up.theirs = replace(k.up.theirs, closed=True)
        elif x is not None:  # it holds nothing back, so the study's own structure stays
            x.theirs = replace(x.theirs, after=[r.block], closed=False)
    stand.sort(key=lambda k: k.up.s)
    row = their_roads.two_between(row, [*own_roads, *stand], at)
    out = keep + [x for x in row if x.theirs is not None] + rest
    line, below = LineString(b.river), float(out[-1].s)
    # A stream that joins below the end of the model stays out. Six such streams came in together at FEMA's last section in Tennessee, with ten times the water that belonged there
    joins = [(mouth, t) for q in sc.inflows for t in q.streams if (mouth := float(line.project(Point(to.transform(*t["mouth"]))))) <= below + 1.0]
    beside_ = lambda row: [_Beside(x, y) for x, y in zip(row[:-1], row[1:]) if x.theirs is not None and x.theirs.after]  # noqa: E731
    out = their_roads.for_the_streams(out, [*own_roads, *stand], [m for m, _ in joins if new[0].s < m < new[-1].s], at, beside_, bool(further or used))
    new = [x for x in out if x.theirs is not None]
    for x, c in ((x, c) for k in stand for x, c in zip((k.up, k.down), k.rest) if c is not None):  # only now that each road has two sections of its own
        x.crest = c
    for x, y in zip(new[:-1], new[1:]):
        x.theirs = replace(x.theirs, after=[_to_the_ends(k, x.theirs, y.theirs) for k in x.theirs.after])
    for x in new:  # a structure along the bank needs all sections beside it
        x.theirs = replace(x.theirs, aside=[k for k in x.theirs.aside if beside(k) <= {q.theirs.rs for q in new}])
    last = 0
    for x in reversed(out):  # river stations: feet above the lower end, none twice; where the study has structures, there is room for their own
        last = max(round(below - x.s) + 1, last + 1 + (len(x.theirs.after) + len(x.theirs.aside) + x.theirs.closed if x.theirs else 0))
        x.rs = f"{last}"
    sc.dam_rs = f"{last + 5}"
    for i, x in enumerate(reversed(sc.sections[:2])):
        x.rs = f"{last + 10 * (i + 1)}"
    sc.nodes = own_roads + stand
    for k in sc.nodes:
        k.rs = f"{int(k.up.rs) - 1 if k.up.theirs is not None else (int(k.up.rs) + int(k.down.rs)) // 2}"
    sc.sections = sc.sections[:2] + out
    sc.river_line = np.array([at.get(id(x), x.at) for x in sc.sections])
    sc.outlet_line = out[-1].line
    joined = {}
    for mouth, t in joins:
        x = out[_joins(out, [*sc.nodes, *beside_(out)], mouth)]
        joined.setdefault(x.rs, Inflow(x.rs, x.line)).streams.append(t)
    sc.inflows = list(joined.values())
    b.banks = [w for w in b.banks if w.s < start or w.s > ours_again]
    was = b.ways
    b.ways = [w for w in was if w.road.s < keep[-1].s or w.road.s > ours_again] + [r.way if r.shut else their_roads.as_theirs(r, b.datum, opening) for r in here if not r.dam and (not r.shut or any(k.way is r.way for k in stand))]
    b.ways.sort(key=lambda w: w.road.s)
    gone = {x for w in was if all(w is not q for q in b.ways) for x in roads.summary([w])}
    b.notes = [x for x in b.notes if x not in gone and not OWN_SECTIONS.search(x)] + roads.summary([w for w in b.ways if w.how == "wall"]) + _of_the_roads(here, stand, others)
    a, z, theirs = start / FT_PER_MI, new[-1].s / FT_PER_MI, "the HEC-RAS model that you gave" if given else "FEMA's own HEC-RAS model"
    b.notes.append((f"From {a:.2f} to {z:.2f} miles below the dam the model has" if rest else f"From {a:.2f} miles below the dam on, the model has")
                   + f" the cross sections, bridges and roughness of {theirs}: {len(new)} sections and {sum(len(x.theirs.after) for x in new[:-1])} bridges, culverts and weirs."
                   + _by_the_solver(new)
                   + (f" That model ends there. Below it the model goes on with {len(rest)} cross sections of OpenEAP's own from the lidar, and no official source confirms the levels there." if rest else "")
                   + (f" {on_it} of its sections, which {'stand' if on_it > 1 else 'stands'} on the dam itself or in its lake, {'are' if on_it > 1 else 'is'} left out." if on_it else "")
                   + (f" {'Weirs' if len(idle) > 1 else 'A weir'} of that model at mile {', '.join(f'{x:.2f}' for x in idle)}, no higher than the river's bed below {'them' if len(idle) > 1 else 'it'}, {'are' if len(idle) > 1 else 'is'} left out: {'they hold' if len(idle) > 1 else 'it holds'} nothing back." if idle else "")
                   + (f" At {along_} places water leaves the river over its bank or levee there, and this 1D model does not follow it any further." if (along_ := sum(len(x.theirs.aside) for x in new)) else ""))
    return [x.theirs for x in new]


def _by_the_solver(new: list[Section]) -> str:
    """What their_friction.kept has made of the study's roughness and ground, for the notes."""
    by, many = np.array([x.theirs.n_by for x in new]), sum(x.theirs.slot is not None for x in new)
    cut = (f" {many} of them {'have' if many > 1 else 'has'} a slot beside the channel, {SLOT_FT:g} ft wide and with next to no water in it, because the riverbed falls steeply there. The solver that a dam failure runs on takes too low a level at such a place, and the water above it "
           "would stand too high. In HEC-RAS a slot looks like a line straight down from the ground. That model has none." if many else "")
    if np.allclose(by, 1.0, atol=0.02):
        return cut
    of = lambda v: f"{v.min():.2f} to {v.max():.2f}" if v.max() - v.min() > 0.02 else f"{v.mean():.2f}"  # noqa: E731
    return (f" Their roughness is {of(by[:, 1])} times that model's in the channel and {of(by[:, [0, 2]])} times beside it. The solver that a dam failure runs on counts the way over the plain in another way than steady flow, and like this the 100-year flood "
            "loses as much height in it as in that model." + cut)


def _no_dam_fails(here: list, start: float, stop: float) -> None:
    """The study's sections have the lake of another dam as it is, with its water for the ground, and nothing in them could run out."""
    for r in here:
        if r.way.dam is not None and start <= r.way.road.s <= stop:
            raise HecError(f"{r.way.road.name}, {r.way.road.mile:g} miles below the dam, is to fail in the flood too. It stands on the stretch where this 1D model has the cross sections of FEMA's model, and those know its lake only as a "
                           "water surface: nothing could run out of it. Choose 2D as the method on the HEC-RAS list, where FEMA's channel and bridges and a second dam that fails go together, or say that this dam holds.")


def _of_the_roads(here: list, stand: list, others: list[float]) -> list[str]:
    """What the notes say about the roads on the stretch with the study's sections. here: their_roads.Here; stand: the ones that the model has as the list says; others: the miles of the study's crossings that are no road of the list."""
    name = lambda r: f"{r.way.road.name} (mile {r.way.road.mile:g})"  # noqa: E731
    has = [r for r in here if r.shut and any(k.way is r.way for k in stand)]
    out, instead = [], [name(r) for r in has if r.block is not None]
    if instead:
        out.append(f"FEMA's model has an opening under {len(instead)} of these roads. This model has what you said on the HEC-RAS list there instead: {', '.join(instead)}. FEMA's published levels are those with the openings, and the "
                   "comparison with them has every one of them open.")
    if gone := [name(r) for r in here if r.shut and all(k.way is not r.way for k in stand)]:
        out.append(f"Not in this 1D model as you said on the HEC-RAS list, because {'they have' if len(gone) > 1 else 'it has'} no room between FEMA's cross sections or no place that is higher than the bed of the stream: {', '.join(gone)}. "
                   "FEMA's model stands there as it is. A 2D model has room for every road.")
    if dams := [name(r) for r in here if r.dam]:
        out.append(f"{', '.join(dams)}: this model has {'these dams' if len(dams) > 1 else 'this dam'} only as FEMA's model does. The spillway and the levels on the HEC-RAS list don't count for {'them' if len(dams) > 1 else 'it'} here.")
    if others:
        many = len(others) > 1
        out.append(f"FEMA's model has {len(others)} more crossing{'s' if many else ''} where the list has no road, at mile {', '.join(f'{m:g}' for m in others)}. {'They stand' if many else 'It stands'} open in this model, as in FEMA's.")
    return out


def stretch(sc) -> Optional[tuple[float, float]]:
    """From how many miles below the dam to how many the model has the sections of FEMA's own model. None: it has none."""
    s = [x.s for x in sc.valley if x.theirs is not None]
    return (s[0] / FT_PER_MI, s[-1] / FT_PER_MI) if s else None


NEVER = 1e6  # ft, a level that no water reaches


def as_given(sc) -> list[list]:
    """[our river station, lowest ground between the bank stations, left and right bank station, feet along the channel to the next section, mean n between the banks, [[from, to, below which level no water flows there], ...]] of the
    sections that are the study's. The ground and the lengths are its file's, the roughness is what OpenEAP made of it for a dam failure (their_friction.py). So the checks (expert/) don't ask why FEMA's own model is as it is."""
    out = []
    for x in sc.valley:
        if (q := x.theirs) is not None:
            bed = np.column_stack([q.sta, q.z])[(q.sta >= q.banks[0]) & (q.sta <= q.banks[1])]
            n = still.mean_n(bed, np.array(q.n, float), float(q.z.max()) + 1.0)
            still_there = [[round(float(v), 2) for v in (a, b, NEVER if kind == "T" else min(top, NEVER))] for a, b, top, kind in (*q.still(), *q.held_off())]
            out.append([x.rs, round(float(bed[:, 1].min()), 2), *(round(float(v), 2) for v in (*q.banks, q.lengths[1])), round(n, 4) if n == n else None, still_there])
    return out


def on_their_sections(rows: list, valley: list[Section], to) -> list:
    """The sections of the study's map (fema_check.Placed) at the model's section with the same line. One without, below our last own section, leaves the comparison: beside a bridge the level between two sections
    says nothing."""
    have = [(x, k := LineString(x.theirs.line), k.interpolate(x.mid / float(x.sta[-1]), normalized=True)) for x in valley if x.theirs is not None]  # with the place of its channel: one made longer has its middle elsewhere
    out = []
    for r in rows:
        if r.s < have[0][0].s - APART_FT:
            out.append(r)
            continue
        q = LineString([to.transform(*p[:2]) for p in r.x.line])
        off, x = min(((max(k.distance(q.interpolate(0.5, normalized=True)), q.distance(bed)), x) for x, k, bed in have), key=lambda y: y[0])
        if off <= SAME_LINE_FT:
            out.append(replace(r, s=x.s))
        elif r.s > have[-1][0].s:
            out.append(r)
    return sorted(out, key=lambda r: r.s)


ALONE = "one_equation.json"  # in FOLDER, see alone
OVER = "over_the_roads.json"
CALM_THERE = "above_the_rims.json"  # in FOLDER, see calm
PAST_THERE = "past_the_rims.json"  # in FOLDER, see past
DROWNED, FLAT, SETTLED = "pressure_and_weir.json", "no_losses_beside.json", "settled_tables.json"  # in FOLDER, see under_water
STOOD = "steady_levels.json"  # in FOLDER, see stood
TAKE, LEAVE = "take", "leave"  # river_model on the HEC-RAS list
FIT, AS_IS = "fit", "as_is"  # river_fit there
FOLDER = "fema_model"  # in the folder of the HEC-RAS part of a run


@dataclass
class TheirModel:
    """FEMA's model for one project: its reaches in the project's coordinates, the 100-year flow at each section (by id of its lines) and the study's own map."""
    reaches: list[TheirReach]
    flows: dict[int, float]
    study: object  # fema_check.Study


def save(run, study, pairs: Sequence[tuple[Path, Path]], epsg: int, near: Sequence[float]) -> Path:
    """Take FEMA's model into the project. pairs: its geometry files (.g01) with the steady flow file (.f01) of each; near: a point of our river, lon and lat."""
    to = projection(epsg)
    known = [np.column_stack(to.transform(*np.array(x.line, float)[:, :2].T)) for x in study.sections if len(x.line) > 1]
    out, rows, was = folder(run) / FOLDER, [], kept(run)
    river = np.column_stack(to.transform(*np.array([p[:2] for p in Reach.of(run).line], float).T))
    out.mkdir(parents=True, exist_ok=True)
    for i, (g, f) in enumerate(pairs, 1):
        reaches = read(g)
        discharges(f, reaches)  # says so now if it has no 100-year flood
        rows.append({"epsg": coordinates(reaches, epsg, near, known, river), "geometry": f"{i}.g01", "flow": f"{i}.f01", "was": Path(g).name})
        for a, b in ((g, f"{i}.g01"), (f, f"{i}.f01")):
            (out / b).write_bytes(Path(a).read_bytes())
    study.save(out / "study.json")
    (out / "model.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    if kept(run) != was:
        for x in (ALONE, OVER, CALM_THERE, PAST_THERE, DROWNED, FLAT, SETTLED, STOOD):
            (out / x).unlink(missing_ok=True)
    return out


def let_in(run) -> bool:
    """Whether a HEC-RAS model of the river that exists already may come into this one: river_model on the HEC-RAS list, as the user has set it, or what the list suggests (usual)."""
    return run.project.models.ras.get("river_model", usual(run)) != LEAVE


def usual(run) -> str:
    """Somebody who has surveyed the river wants the survey in the model, and FEMA's sections would take its place. So nobody looks for them then, but a model that is in the project already stays."""
    from . import survey

    return TAKE if kept(run) or survey.path(run, run.project.models.ras) is None else LEAVE


def usual_fit(run) -> str:
    from . import level

    return AS_IS if level.for_unsteady_flow(run) else FIT


def fits(run) -> bool:
    """Whether the lengths beside the channel and the roughness of the river's own model are fitted to a dam failure (_fit, their_friction.py): river_fit on the HEC-RAS list, as the user has set it, or what the list suggests."""
    return run.project.models.ras.get("river_fit", usual_fit(run)) != AS_IS


def mark(run) -> str:
    """Which model of FEMA's the project's own one is made with, "" for none."""
    return kept(run) if let_in(run) else ""


def kept(run) -> str:
    """Which model of FEMA's lies in the project, whether the user lets it in or not, "" where there is none."""
    at = folder(run) / FOLDER
    files = sorted(at.glob("*.?01")) + [at / "study.json"] if (at / "model.json").exists() else []
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16] if files else ""


def alone(run, of: str = ALONE) -> list[str]:
    """The bridges of FEMA's model, by their stations there, that a run of ours has given one equation (_Beside.more)."""
    try:
        return json.loads((folder(run) / FOLDER / of).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def over(run) -> list[str]:
    """The sections of FEMA's model, by their stations there, whose road a run of ours has made a weir from its lowest point on (_Beside.more)."""
    return alone(run, OVER)


def calm(run) -> list[str]:
    """The sections of FEMA's model, by their stations there, that a flood of ours needed with ground that carries only the water above its rim (TheirSection.above_rims)."""
    return alone(run, CALM_THERE)


def past(run) -> list[list]:
    """[its station in FEMA's model, level]: the sections beside a road where a run of ours has made the ground flow whose rim stands below that level (TheirSection.past_rims)."""
    return alone(run, PAST_THERE)


def drowned(run) -> dict[str, list[str]]:
    """The sections of FEMA's model, by their stations there, whose bridge a run of ours has given another table because it is deep under water (under_water): the ones with pressure flow and a weir, the ones where nothing is lost beside it."""
    return {name: x for name in (DROWNED, FLAT) if (x := alone(run, name))}


def stood(run) -> list[list]:
    """[its station in FEMA's file, feet below the dam, level, cfs] at each section of FEMA's model: its 100-year flood in HEC-RAS's steady flow, with the model as it stands in FEMA's file (fema_check.run_1d). Empty: not known yet."""
    return alone(run, STOOD)


def keep_stood(run, rows: Sequence[Sequence]) -> None:
    (folder(run) / FOLDER / STOOD).write_text(json.dumps(rows), encoding="utf-8")


def covered(rows: Sequence[Sequence], by: Sequence[Sequence]) -> bool:
    """Whether `by` knows the flood at each section of rows. Both as `stood` gives them."""
    return all(_near(by, q[1]) is not None for q in rows)


def _near(rows: Sequence[Sequence], s: float) -> Optional[tuple[float, float]]:
    """(level, flow) at the section that stands there. One that OpenEAP has doubled has those of its twin beside it."""
    q = min(rows, key=lambda q: abs(q[1] - s), default=None)
    return (float(q[2]), float(q[3])) if q is not None and abs(q[1] - s) <= SAME_LINE_FT else None


def keep_alone(run, sc) -> None:
    """A bridge that a run has given one equation keeps it: in the next model of the project, and when its river is held against FEMA's levels."""
    _keep(run, ALONE, [k.up.theirs.rs for k in bridges(sc) if k.up.theirs.alone])
    _keep(run, OVER, [k.up.theirs.rs for k in bridges(sc) if k.up.theirs.over])
    _keep(run, PAST_THERE, [[x.rs, x.past] for k in bridges(sc) for x in k.beside if x is not None and x.past is not None])
    for name, what in ((DROWNED, "drowned"), (FLAT, "flat"), (SETTLED, "settled")):
        _keep(run, name, [x.rs for k in bridges(sc) for x in k.beside if x is not None and getattr(x, what)])


def keep_calm(run, sc) -> None:
    """The same for sections whose ground carries only the water above its rim. Only after floods that got through that way: another way of computing may have to take its place."""
    _keep(run, CALM_THERE, [x.theirs.rs for x in sc.valley if x.theirs is not None and x.theirs.calm])


def _keep(run, name: str, rs: list) -> None:
    now = was = alone(run, name)
    for x in rs:
        if x not in now:
            now = [y for y in now if isinstance(y, str) or y[0] != x[0]] + [x]  # a newer level takes the place of the one before it
    if now != was:
        (folder(run) / FOLDER / name).write_text(json.dumps(now), encoding="utf-8")


def load(run, epsg: int) -> Optional[TheirModel]:
    """FEMA's model where the project has one and the user lets it in."""
    from .fema_check import Study

    if FOLDER in run.cache:  # for one comparison (fema_check.run_2d), without a change to the project
        return run.cache[FOLDER]
    at = folder(run) / FOLDER
    if not (at / "model.json").exists() or not let_in(run):
        return None
    reaches, flows, named, roads, still, levels = [], {}, alone(run), over(run), calm(run), dict(past(run))
    deep, flat, settled = (set(alone(run, name)) for name in (DROWNED, FLAT, SETTLED))
    for r in json.loads((at / "model.json").read_text(encoding="utf-8")):
        mine = moved(read(at / r["geometry"]), r["epsg"], epsg)
        flows |= discharges(at / r["flow"], mine)
        for q in mine:
            q.sections = [one_equation(x) if x.rs in named else x for x in q.sections]
            q.sections = [from_its_crest(x) if x.rs in roads else x for x in q.sections]
            q.sections = [replace(under_water(x) if x.rs in deep else x, flat=x.rs in flat, settled=x.rs in settled) for x in q.sections]
            for i, x in enumerate(q.sections):
                y = x.above_rims() if x.rs in still else x
                y = y.past_rims(levels[x.rs]) if x.rs in levels else y
                if y is not x:
                    q.sections[i] = y
                    if id(x.body) in flows:  # they go by the lines of the section
                        flows[id(y.body)] = flows.pop(id(x.body))
        reaches += mine
    return TheirModel(reaches, flows, Study.load(at / "study.json"))


def into(run, b, water=None, weirs: Collection[str] = (), flow: Optional[Callable[[], Callable[[float], float]]] = None, calm: Sequence[tuple[float, float]] = ()) -> Optional[TheirModel]:
    """Put the project's FEMA model, if it has one, into the 1D model b. flow: gives what splice wants to know of the flood before the first look; calm: as in ras1d.build."""
    from . import fema_check as F
    from . import level, roads

    if (m := load(run, b.epsg)) is None:
        return None
    mapped = F.place(m.study, F.whole_river(run, b.river, b.epsg), b.epsg)
    splice(b, m.reaches, projection(b.epsg), lambda s: F.level_at(mapped, s), water, further=True, weirs=weirs, flow=flow() if flow is not None and water is None else None, flows=m.flows,
           calm=lambda s: bool(run.cache.get(CALM)) or any(lo <= s <= hi for lo, hi in calm), fit=fits(run), given=level.whose(run) == level.YOURS, published=[q.s for q in mapped], stood=stood(run))
    run.cache[SWITCHES] = sum(bool(switching(x)) for x in b.scene.valley)
    b.notes += roads.summary(b.ways, run)
    return m


def near_the_dam(run, b, v: dict) -> None:
    """The roughness that HEC advises right below a dam that fails, on the study's sections as on our own (their_friction.below_dam). Not where that model is to stay as it is in its files (fits). v: the values of the HEC-RAS list."""
    if fits(run) and (said := their_friction.below_dam(b.scene.valley, float(v["near_dam_n"]), float(v["near_dam_ft"]))):
        b.notes.append(said)


def size(sc, plans: list, water=None) -> None:
    """How much water HEC-RAS's tables for the study's bridges have to hold: the largest flow of the plans, and the highest level, that of the first run or, without one, the level that this flow needs there. The ends of the
    section are no measure for it: below a dam in Kentucky the flood rose past the table that ended 5 ft above them, and HEC-RAS lost its solution there with every way of computing."""
    if not any(x.theirs is not None for x in sc.valley):
        return
    from . import road_tables

    k = bridges(sc)
    for x, q in zip(k, road_tables.most(sc, plans, k)):
        if water is None:
            top = max(float(max(x.up.theirs.z[0], x.up.theirs.z[-1])) + TABLE_OVER_FT, *(road_tables.highest(sc, x, _over(y, x.up.theirs), float(q), WEIR) for y in x.up.theirs.after))
        else:
            top = float(water.at([x.up.s])[0]) + TABLE_OVER_FT
        x.up.table = (round(top, 1), float(q))


def _over(block: list[str], x: TheirSection) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """(stations, levels) of what the water meets on its way over a road in the study's file, None for a structure without one: the top of the road, and beside it the ground of the section above it. Two footbridges in
    Kentucky are 44 and 17 ft long: over them alone the flood of a dam failure would have to stand 130 and 250 ft deep, and with a table that ends so high no step of it is close to the water."""
    if (rows := their_roads.deck(block)) is None:
        return None
    sta, top, _ = rows[1]
    has = np.isfinite(sta) & np.isfinite(top)
    if has.sum() < 2:
        return None
    at = np.union1d(x.sta, sta[has])
    return at, np.maximum(np.interp(at, x.sta, x.z), np.interp(at, sta[has], top[has], left=-np.inf, right=-np.inf))


def bridges(sc) -> list["_Beside"]:
    """The study's structures across the river, by the two sections they stand between."""
    return [_Beside(a, b) for a, b in zip(sc.valley[:-1], sc.valley[1:]) if a.theirs is not None and a.theirs.after]


def one_equation(x: TheirSection) -> TheirSection:
    """The section with low flow under its bridge by the energy equation alone. A study can have the momentum or Yarnell's equation beside it, and HEC-RAS then takes the answer with the most energy. For some flows one of them has
    none, and HEC-RAS's table jumps from the one to the other: in Kansas it held the water above a bridge at one level from 25,951 to 42,272 cfs, 7.2 ft too high, and with the energy equation alone it did not."""
    after = [[_ONE_EQUATION.sub(r"\g<1>-1 , 0 , 0 \g<2>", y) for y in block] for block in x.after]
    return x if after == x.after else replace(x, after=after, alone=True)


def from_its_crest(x: TheirSection, level: Optional[float] = None) -> TheirSection:
    """The section with water over the road below it as soon as it stands above the road's lowest point. A study can name a higher level from which HEC-RAS asks at all whether water runs over the road ("Min Weir Flow El"). Up to there it
    sends all of a flow through the culvert, even with the water feet over the road. In steady flow a large flood is past that. In the table for the dam failure's solver the level of the last small flow holds for all larger ones
    until the right one passes it: at a levee road in Kansas (KS01960) 976.7 ft from 505 to 7,305 cfs, where FEMA's 4,504 cfs stand at 975.6. With that field empty the table was right. level: the one that HEC-RAS held, where only
    this can be its cause; None: the road has shown it before."""
    from .their_roads import deck

    after = []
    for block in x.after:
        d = deck(block)
        if d and len(d[0]) > 6 and d[0][6] and (level is None or np.nanmin(np.r_[d[1][1], np.inf]) < level < float(d[0][6]) + 0.5):
            i = next(i for i, y in enumerate(block) if y.startswith("Deck Dist")) + 1
            cells = block[i].split(",")
            block = [*block[:i], ",".join([*cells[:6], " ", *cells[7:]]), *block[i + 1:]]
        after.append(block)
    return x if after == x.after else replace(x, after=after, over=True)


def under_water(x: TheirSection) -> TheirSection:
    """The section with high water at its bridge as pressure flow under it and a weir over the road, where the study has the energy equation alone.

    HEC advises the energy equation for bridges deep under water, and steady flow is right with it. But HEC-RAS's table for the unsteady solver goes wrong with it there. In North Dakota (ND00039) and Nevada (NV00147) it had the water
    above such bridges 1 to 3 ft higher than HEC-RAS's own steady flow with the same bridge, equation and water below it, and FEMA's flood stood that much too high for miles. With pressure flow and a weir HEC-RAS goes over to the
    energy equation by itself where the road is drowned, and the tables came within 0.1 ft of that steady flow. Where they did not, the table's losses for the water that narrows above the bridge and widens below it were the reason
    (OH00479): it was right without them (flat). The solver itself does not count them there anyway.

    With the energy equation alone the table can also go to the top of the deck in one step and stay there. An old railroad bridge in Ohio (OH00717) has its deck 6 ft above the banks that lead to it. From 23,564 to 143,839 cfs the table
    had the water at that deck, 6.8 ft too high, and at the same level with other points in it. The flow in the river below jumped between 23,000 and 95,000 cfs. With pressure flow and a weir the table was right."""
    after = [[_HIGH_FLOW.sub(r"\g<1> 0 \g<2>", y) for y in block] for block in x.after]
    return x if after == x.after else replace(x, after=after, drowned=True)


def beside_a_weir(q: TheirSection) -> TheirSection:
    """The study's section right above a weir, where ground without flow lets only the water above its rim flow if the study's flood stays below that rim.

    To HEC-RAS the ground beside a weir is a part of its crest. Behind a rim (F, as in most of FEMA's files) it stays out until the energy of the water above reaches the rim, and then all of it counts at once, from the ground up. In the
    Great Miami River in Ohio (OH00515) that is a field 1,630 ft wide with its rim at 856.0 ft, beside a low dam of 220 ft. FEMA's own flood in the solver of the dam failure came to that energy for a moment, the flow over the dam jumped
    from 23,000 to 156,000 cfs from one step to the next, and HEC-RAS lost the solution at every interval. A river that gets over such a bank runs over it with the depth above the bank, and that is what permanent ground does.
    Ground that the study's own flood covers stays as it is, or that flood would stand higher."""
    (i, j), still, top = q._still(), q.still(), -math.inf
    if q.known is not None:
        p = their_friction.parts(q, q.known[0])
        top = q.known[0] + (0.0 if p is None else (q.known[1] / float(p.area.sum())) ** 2 / (2 * 32.174))
    if q.full is not None or not any(z[3] != "T" and z[2] > top for z in still):
        return q
    return replace(q, banked=True, body=[*q.body[:i], *_still_lines([(*z, "T" if z[2] > top else kept) for *z, kept in still]), *q.body[j:]])


def _miles(at: list[str]) -> str:
    return " and ".join([", ".join(at[:-1]), at[-1]] if len(at) > 1 else at)


def told(sc) -> list[str]:
    """What a flood has made OpenEAP compute in another way than FEMA's file says, for the notes: ground beside the stream, bridges with one equation, roads that are a weir from their lowest point on, ground beside a road, and bridges deep
    under water."""
    has = lambda x, what: x is not None and getattr(x, what) is not None  # noqa: E731
    at, roads, free, deep = ([f"{k.up.s / FT_PER_MI:.2f}" for k in bridges(sc) if is_so(k)] for is_so in (lambda k: k.up.theirs.alone, lambda k: k.up.theirs.over, lambda k: any(has(x, "past") for x in k.beside),
                                                                                                      lambda k: k.up.theirs.drowned or k.up.theirs.flat))
    calm, out = [x.s / FT_PER_MI for x in sc.valley if x.theirs is not None and x.theirs.calm], []
    if calm:
        out.append(f"At {len(calm)} of FEMA's cross sections, {f'from mile {calm[0]:.2f} to {calm[-1]:.2f}' if len(calm) > 1 else f'mile {calm[0]:.2f}'}, ground beside the stream carries only the water above its rim. In FEMA's file "
                   "all of it begins to flow as soon as the water stands over the rim, and HEC-RAS did not get through this flood that way. The comparison with FEMA's levels has the same ground.")
    if at:
        out.append(f"FEMA's bridge{'s' if len(at) > 1 else ''} {_miles(at)} miles below the dam: low flow there is computed with the energy equation alone. FEMA's file has another equation beside it, and with both HEC-RAS's table "
                   "held the water above the bridge too high at some flows, by feet, or ended below the flood. The comparison with FEMA's levels takes the same way.")
    if roads:
        out.append(f"The road{'s' if len(roads) > 1 else ''} {_miles(roads)} miles below the dam: water runs over it as soon as it stands above the road's lowest point. FEMA's file names a higher level for that, and with it HEC-RAS's "
                   "table held the water above the road too high for all larger flows, by feet. The comparison with FEMA's levels takes the same way.")
    if free:
        out.append(f"The road{'s' if len(free) > 1 else ''} {_miles(free)} miles below the dam: the ground right beside the opening carries flow from the bed up. In FEMA's file it stands still until the water is over a rim, and with that "
                   "rim HEC-RAS's table held the water above the road too high for all larger flows, by feet, or ended below the flood. A flood that stands above the rim flows there in both. The comparison with FEMA's levels has the same ground.")
    if (by := [f"{x.s / FT_PER_MI:.2f}" for x in sc.valley if x.theirs is not None and x.theirs.banked and x.theirs.after]):
        out.append(f"The weir{'s' if len(by) > 1 else ''} {_miles(by)} miles below the dam: FEMA's file keeps ground beside {'them' if len(by) > 1 else 'it'} without flow up to a rim. Here that ground carries only the water above its rim. As the file "
                   "has it, HEC-RAS takes all of it for a part of the weir as soon as the water reaches the rim, and the flow over the weir jumps. FEMA's own flood stays below that rim, so its levels stay as they are.")
    if deep:
        flat = any(k.up.theirs.flat for k in bridges(sc))
        out.append(f"The bridge{'s' if len(deep) > 1 else ''} {_miles(deep)} miles below the dam: high water there is computed as pressure flow under the bridge and a weir over the road, where FEMA's file has the energy equation"
                   + (", and HEC-RAS's table counts no loss where the water narrows above a bridge and widens below it" if flat else "") + ". As FEMA's file has it, HEC-RAS's table had the water above it at a wrong level: FEMA's 100-year flood at "
                   "another one than HEC-RAS's steady flow with the same water below the bridge, or larger floods too high, by feet. The comparison with FEMA's levels takes the same way.")
    return out


@dataclass
class _Beside:
    up: Section
    down: Section

    @property
    def rs(self) -> str:
        return self.up.rs

    @property
    def name(self) -> str:
        return f"FEMA's bridge {self.up.s / FT_PER_MI:.2f} miles below the dam"

    @property
    def crest(self) -> float:
        """The lowest level at which water gets over the road, beside the opening."""
        return min((float(over[1].min()) for y in self.up.theirs.after if (over := _over(y, self.up.theirs)) is not None), default=math.inf)

    @property
    def beside(self) -> tuple[TheirSection, Optional[TheirSection]]:
        """The study's sections right above and right below it."""
        return self.up.theirs, self.down.theirs

    @beside.setter
    def beside(self, x: tuple[TheirSection, Optional[TheirSection]]) -> None:
        self.up.theirs, self.down.theirs = x

    def more(self, times: float, level: Optional[float] = None, water: Optional[tuple[float, float]] = None, deep: bool = False) -> str:
        """Another table for it, and how it is made: with one equation in place of several, and with a road that is a weir from its lowest point on where the wrong level (level) lies between that one and the one that FEMA's file
        names for it. Then with ground beside it that flows from the bed up where that level is over its rim. Then as under_water has it where the wrong level is over the road, or where the table has FEMA's flood at another level than
        HEC-RAS's steady flow (deep). At last with room for so many times the flow, and for the higher water that comes with it. water: how high this flood stands right above and right below it where that is less than a rim, see
        road_tables.Tries."""
        was = self.up.theirs
        energy = one_equation(was)
        self.up.theirs = from_its_crest(energy, level) if level is not None else energy
        if self.up.theirs is not energy:
            return "with water over that road as soon as it stands above its lowest point" + ("" if energy is was else ", and with the energy equation alone for low flow under it")
        if energy is not was:
            return "with the energy equation alone for low flow under that bridge"
        now = tuple(x if x is None or level is None else x.past_rims(min(level if x.past is None else max(level, x.past), top)) for x, top in zip(self.beside, water or (math.inf, math.inf)))
        if any(a is not b for a, b in zip(now, self.beside)):
            self.beside = now
            return "with the ground beside that road open to the flow, as FEMA's file has it once the water stands over its rim"
        if (deep or level is not None and level > self.crest) and (x := under_water(was)) is not was:
            self.up.theirs = x
            return "with pressure flow and a weir at that bridge in high water"
        if deep and not was.flat:
            self.beside = tuple(x if x is None else replace(x, flat=True) for x in self.beside)
            return "without a loss where the water narrows above that bridge and widens below it"
        top, q, *_ = self.up.table
        self.up.table = (round(top + TABLE_OVER_FT, 1), times * q)
        return "with other points in that table"

    def over(self, i: int) -> Optional[tuple[tuple[np.ndarray, np.ndarray], float]]:
        """What the water meets on its way over the road at structure number i there (_over), and the coefficient of the flow over it. None for one that is no bridge or culvert."""
        block = self.up.theirs.after[i]
        if block[0].split("=")[1].split(",")[0].strip() not in ("2", "3") or (road := _over(block, self.up.theirs)) is None:
            return None
        coef = (their_roads.deck(block)[0] + [""] * 3)[2]
        return road, float(coef) if coef.strip() else WEIR


__all__ = ["TheirModel", "TheirReach", "TheirSection", "along", "as_given", "beside", "bridges", "channel_n", "coordinates", "discharges", "into", "into_ground", "load", "moved", "on_their_sections", "read", "save", "size", "splice", "stretch"]
