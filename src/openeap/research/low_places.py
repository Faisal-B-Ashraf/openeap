"""Low places in the rim of a reservoir away from its dam, where the water of a large flood leaves into another valley.

HEC-HMS and HEC-RAS have the reservoir as a bowl, with the dam and its spillways as the only ways out, and the maps of a plan show the valley below the dam. A saddle between two hills or a road over the divide can lie
lower than the top of the dam. Then a large flood runs over there as well, to people whom no map shows. On the national ground of 33 ft 5 of 175 dams with a clear line have such a place farther than 500 ft from the dam and
a foot or more under its top. One, at Aylesworth Creek in Pennsylvania, is a dike that the inventory lists. The finest lidar shows that dike as high as the dam, and such a place at 1 of 25 dams:
at Hancock Brook in Connecticut a railroad passes the end of a dike 3.1 ft under the top of the dam, and its cut leads down another valley.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..plain import figures
from . import place
from . import reservoir as RS

FAR_FT = 500.0  # what lies closer to the dam's ends belongs to the dam: its spillways, or the ground where it joins the hill. And two places closer to each other than this are one
DEEP_FT = 1.0  # under the top of the dam. The lidar is good to about half a foot, and the ground of the wide look to less
REACHED_FT = 0.5  # the design flood stands so far over it
BACK_FT = 5280.0  # where the water comes back to the stream so close to the place it belongs to the flood below the dam, as from a spillway beside it
DOWN_FT, WIDE_PX, CELL_FT = 10_560.0, 700, 30.0  # so far around the dam its way is looked for, on cells no finer than this
NEAR_FT = 1500.0  # another structure of the reservoir that is so close to a place probably stands in it
MOST = 6


def away(w: dict, length_ft: float) -> float:
    """How far a place (reservoir._told) is from the nearer end of the dam."""
    return math.hypot(max(abs(w["along_ft"]) - length_ft / 2, 0.0), w["up_ft"])


def around(at: "RS._Around", s: "RS.Sides", lake: np.ndarray, out: np.ndarray, water: float, line: np.ndarray, crest_ft: float, height_ft: float, closer, main: tuple[float, float], taken: np.ndarray) -> list[dict]:
    """The low places in the rim of the ground that drains to the lake, as in reservoir.measure, but for the lowest way out: it stands at `main`, and the opening through the cells `taken`. Each is looked at again on
    finer cells, because the wide ones leak through a thin wall."""
    from scipy import ndimage

    rim, *both = RS.rim_of(at.z, s.mine)
    low, cells = rim < crest_ft, np.zeros(at.z.shape, bool)
    cells[tuple(both[0][low].T)] = True
    part = ndimage.label(ndimage.binary_dilation(cells, np.ones((3, 3))), np.ones((3, 3)))[0][tuple(both[0].T)]
    first, found = {}, []
    for i in np.flatnonzero(low)[np.argsort(rim[low], kind="stable")]:
        first.setdefault(int(part[i]), int(i))
    for k, i in first.items():
        on, one, other = low & (part == k), *(tuple(int(v) for v in q[i]) for q in both)
        if rim[i] > crest_ft - DEEP_FT or len(found) == MOST:
            break
        if taken[tuple(both[0][on].T)].any() or away(RS._told(line, 0.0, at.at(one), 0.0), at.length) <= FAR_FT:
            continue
        here = s._replace(ft=float(rim[i]), cell=one, beyond=other, way=lambda a=one, b=other: s.way(a, b))
        near, rest = RS.closely(at, here, lake, water, line, crest_ft, height_ft, closer), at.z
        if near is not None:
            rest = at.z.copy()
            rest[near.seen] = 1e5  # what the finer cells show counts by them
            here = here._replace(ft=near.ft)
        if here.ft > crest_ft - DEEP_FT:
            continue
        xy = near.at if near is not None else at.at(one)
        if min(math.dist(xy, q) for q in (main, *(w["xy"] for w in found))) < FAR_FT:  # another part of the same saddle
            continue
        gate = np.zeros(at.z.shape, bool)
        for q in both:
            gate[tuple(q[on].T)] = True
        through = RS.lets_out(rest, here, lake, out, crest_ft, at.gr.step, gate) + (near.through if near is not None else 0.0)
        w = RS._told(line, here.ft, xy, RS.weir(through, here.ft, crest_ft))
        found.append({**w, "end": at.at(tuple(here.way()[-1]))})
    return found


def beyond(got: dict, line: np.ndarray, crest_ft: float, water_ft: Optional[float], height_ft: float, ground) -> Optional[np.ndarray]:
    """Where the water goes from each place of such a look (reservoir.measure) that lies away from the dam, the lowest way out of all among them: `meets`, where it comes to the stream from the foot of the dam, None where it
    leaves for another valley, and `back`, whether that is near the place.

    Some lead only into a hollow that has no way out under the top of the dam. Such a place is no way out, but a narrow spot in the reservoir itself, and the look ended right behind it. They are left out, and the corners
    of a box around the reservoir with these hollows come back, for another look. None where there is none. ground: gives the ground in a box, on cells of a size."""
    from scipy import ndimage

    from ..hec.still import lowest_ways

    far = [w for w in (got["way_out"], *got["others"]) if w["ft"] <= crest_ft - DEEP_FT and away(w, float(np.hypot(*(line[0] - line[-1])))) > FAR_FT]
    if not far:
        return None
    (x, y), reach = line.mean(0), max(DOWN_FT, *(math.dist(w["xy"], line.mean(0)) + BACK_FT for w in far))
    at = RS._Around(ground((x - reach, y - reach, x + reach, y + reach), max(CELL_FT, 2 * reach / WIDE_PX)), line)
    at.z = z = at.dammed(crest_ft, 0.8 * at.gr.step)
    water, lake, as_high = at.lake(crest_ft, water_ft, height_ft) or at.lake(crest_ft, None, height_ft) or (0.0, np.zeros(z.shape, bool), np.zeros(z.shape, bool))
    mine = RS.sides(z, lake, at.outside(crest_ft, water, height_ft, as_high)).mine if lake.any() else lake
    cell = np.arange(z.size).reshape(z.shape)
    two = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1]))
    one, other = (np.concatenate([cell[q[k]].ravel() for q in two]) for k in (0, 1))
    level, order, before = lowest_ways(z.ravel(), one, other, np.unique(np.r_[cell[0], cell[-1], cell[:, 0], cell[:, -1]]), down=True)
    last = np.full(z.size, z.size)
    last[order] = before

    def way(i: int) -> np.ndarray:
        """The cells from this one down to the edge of the ground."""
        out = []
        while i != z.size:
            out.append(i)
            i = int(last[i])
        return np.array(out)

    stream = np.zeros(z.size, bool)
    stream[way(int(np.where(at.below(crest_ft, water, height_ft), z, np.inf).argmin()))] = True
    stream = ndimage.binary_dilation(stream.reshape(z.shape), np.ones((5, 5))).ravel()
    parts, hollows = ndimage.label(z <= crest_ft, np.ones((3, 3)))[0], np.zeros(z.shape, bool)
    for w in far:
        r, c = (int(np.clip(v / at.gr.step, 1, n - 2)) for v, n in zip((at.gr.y1 - w["end"][1], w["end"][0] - at.gr.x0), z.shape))
        dr, dc = np.unravel_index(z[r - 1:r + 2, c - 1:c + 2].argmin(), (3, 3))  # in a cut that is hardly wider than these cells
        r, c = r + int(dr) - 1, c + int(dc) - 1
        w["back"], w["meets"] = True, None
        if mine[r, c] or level[cell[r, c]] > crest_ft - DEEP_FT:
            hollows |= (parts == parts[r, c]) & (mine == mine[r, c]) if parts[r, c] else cell == cell[r, c]
            got["others"] = [o for o in got["others"] if o is not w]
            continue
        there = way(int(cell[r, c]))
        met = np.flatnonzero(stream[there])
        if len(met):
            w["meets"] = at.at(tuple(int(v) for v in np.unravel_index(there[met[0]], z.shape)))
        w["back"] = w["meets"] is not None and math.dist(w["meets"], w["xy"]) <= BACK_FT
    if not hollows.any():
        return None
    r, c = np.nonzero(hollows | (mine & (z <= crest_ft)))
    return np.array([at.at((r.min(), c.min())), at.at((r.max(), c.max()))])


def reached(ev, dam, offset_ft: Optional[float], pool_ft: float) -> list[dict]:
    """Those of the research that the reservoir at this level runs over, the lowest first, each with its level in the project's own datum. The lowest way out of all is one of them where it lies away from the dam too and its
    water doesn't come back to the stream there. Nothing where the lidar doesn't show the top of the dam, because the levels count down from it."""
    v, top = ev.first(RS.FACT) if ev is not None else None, RS.top_of_dam(dam)
    if v is None or top is None or (RS.tie(ev, dam) or (0.0, ""))[1]:
        return []
    off, length = float(offset_ft) if offset_ft is not None else v["crest_ft"] - top, float(getattr(dam, "crest_length_ft", None) or 0.0)
    main = v["way_out"]
    rows = [*([main] if main.get("back") is False and main["ft"] <= v["crest_ft"] - DEEP_FT and away(main, length) > FAR_FT else []), *(w for w in v.get("others") or [] if not w["back"])]
    return [{**w, "level_ft": round(w["ft"] - off, 1)} for w in sorted(rows, key=lambda w: w["ft"]) if w["ft"] - off <= pool_ft - REACHED_FT]


def _title(w: dict, dam, structures: Optional[dict]) -> str:
    """One of them: its level, where it is, how much runs over it, what the inventory lists there, and where the water goes."""
    here = (float(dam.longitude), float(dam.latitude))
    far = place.far_ft(here, w["at"])
    where = f"{figures(far / 5280, 2)} miles" if far > 2640 else f"{figures(far, 2)} ft"
    dike = min((r for r in (structures or {}).get("found") or []), key=lambda r: place.far_ft(w["at"], (r["longitude"], r["latitude"])), default=None)
    named = dike is not None and dike.get("toward") and place.far_ft(w["at"], (dike["longitude"], dike["latitude"])) < NEAR_FT
    return (f"at {w['level_ft']:,.1f} ft, {where} {place.toward(here, w['at'])} of the dam ({w['at'][1]:.5f}, {w['at'][0]:.5f}), about as wide as a weir of {figures(w['weir_ft'], 2)} ft"
            + (f", near {dike.get('name') or 'a structure without a name'} (NID {dike['nid_id']})" if named else "")
            + (f", from where the water comes back to the stream {place.far_ft(w['at'], w['meets']) / 5280:.1f} miles away" if w.get("meets") else ", from where the water does not come back to the stream within two miles of the dam"))


def _listed(places: list[dict], dam, structures: Optional[dict]) -> str:
    return ("a low place in its rim " if len(places) == 1 else f"{len(places)} low places in its rim: ") + "; ".join(_title(w, dam, structures) for w in places)


def says(places: list[dict], dam, pool_ft: float, structures: Optional[dict] = None) -> str:
    """The question about them. structures: the fact reservoir.other_structures."""
    one = len(places) == 1
    spills = [w for w in places if any(abs(o.crest_elev_ft - w["level_ft"]) < 0.3 for o in dam.outlets if getattr(o, "crest_elev_ft", None) is not None)]
    return (f"In the design flood water leaves the reservoir away from the dam too, by the lidar. The reservoir rises to {pool_ft:,.1f} ft, over {_listed(places, dam, structures)}. HEC-HMS and HEC-RAS don't know "
            f"{'this place' if one else 'these places'} and keep that water behind the dam, so the flood below the dam comes out rather too high. But the ground on the other side is on no map, and nobody there is on the list of "
            "people to warn. "
            + (f"OpenEAP has taken the one at {spills[0]['level_ft']:,.1f} ft for the spillway, and lets its water into the valley below the dam. " if spills else "")
            + f"Look at {'it' if one else 'them'} on an aerial photo and in the dam's drawings. The lidar can show a dike or a thin wall there lower than it is. Where water can leave, find out with an engineer where it goes and "
            "who has to be warned there, or confirm that another plan covers it.")


def left_out(places: list[dict], dam, pool_ft: float, structures: Optional[dict] = None) -> str:
    """What the maps of a plan leave out, for its readers."""
    return (f"In the design flood the reservoir rises to {pool_ft:,.1f} ft. By the lidar the water then leaves it away from the dam too, over {_listed(places, dam, structures)}. The maps in this plan don't show where that "
            "water goes.")


def key(places: list[dict]) -> str:
    """What an approval stands for: it counts no longer when the list changes."""
    return ";".join(f"{w['level_ft']:.1f}@{w['at'][1]:.4f},{w['at'][0]:.4f}" for w in places)
