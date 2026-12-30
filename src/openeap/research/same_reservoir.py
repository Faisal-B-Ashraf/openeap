"""Other dams and dikes that hold the same reservoir.

A plan maps the failure of one dam. Where another one holds the same water, such as a dike across a low place of the reservoir's shore, its failure sends the flood down a valley of its own, to people whom this plan
doesn't name. The National Inventory of Dams lists these structures one by one. In an edition of 2018, of 24,873 with a high or significant hazard 846 share their ID with another one, and 540 more have a neighbor
with the same volume on record. Going by the names, 21 of 36 of these neighbors, drawn by chance, hold the same reservoir, and 10 do not.
"""

from __future__ import annotations

from typing import Any, Optional

from ..plain import figures
from . import dams, place

FACT = "reservoir.other_structures"
WITHIN_MI = max(dams.SAME_RESERVOIR_MI)
SAME_DAM_MI = 0.08  # two records closer than this are of one dam, unless its ID says otherwise


def found(dam, near: list[dict], count: Any = None) -> Optional[dict]:
    """What the inventory has of other structures at this dam's reservoir. dam: anything with the project's dam fields. near: its records around the dam (data/nid.query_nearby). count: how many structures the dam's own
    record counts. None where nothing speaks for one."""
    here, own = (dam.longitude, dam.latitude), str(dam.nid_id or "").strip().upper()
    miles = lambda r: dams._miles(*here, *dams._xy(r))  # noqa: E731
    near = [r for r in near if dams._xy(r)]
    plain = lambda name: str(name or "").strip().casefold().removesuffix(" dam")  # noqa: E731
    named = lambda r: plain(r.get("name")) == plain(dam.name)  # noqa: E731
    mine = [r for r in near if own and str(r.get("nidId") or "").strip().upper() == own]  # a dike can carry the very ID of its dam
    me = min(mine, key=lambda r: (not named(r), miles(r)), default=None)
    held = [(*here, [float(v) for v in (dam.max_storage_acft, dam.normal_storage_acft, *(dams._storage(r) for r in mine)) if v])]
    rows = []
    for r in near:
        if r is me:
            continue
        i, far = str(r.get("nidId") or "").strip().upper(), miles(r)
        by_id = bool(own) and dams._base(i) == dams._base(own)
        if by_id or far >= SAME_DAM_MI and dams._companion(r, held):
            rows.append({"nid_id": i, "name": str(r.get("name") or "").strip() or None, "height_ft": _number(r.get("damHeight")), "longitude": dams._xy(r)[0], "latitude": dams._xy(r)[1], "miles": round(far, 2),
                         "toward": place.toward(here, dams._xy(r)) if far >= SAME_DAM_MI else None, "by_id": by_id})
    n = int(_number(count) or 0)
    return {"count": n, "found": sorted(rows, key=lambda r: r["miles"])} if rows or n else None


def _number(v: Any) -> Optional[float]:
    try:
        return float(v) or None
    except (TypeError, ValueError):
        return None


def title(r: dict) -> str:
    """One of them, with its height and where it stands."""
    where = "at the dam's own place on record" if not r.get("toward") else f"{figures(r['miles'], 2)} mile{'' if r['miles'] == 1 else 's'} {r['toward']} of the dam"
    return f"{r.get('name') or 'one without a name'} (NID {r['nid_id']}, " + (f"{r['height_ft']:g} ft high, " if r.get("height_ft") else "") + f"{where})"


def _held_by(rows: list[dict]) -> str:
    """Which of them the inventory puts at this reservoir, and which only have its volume."""
    sure, like = [title(r) for r in rows if r["by_id"]], [title(r) for r in rows if not r["by_id"]]
    out = [f"By the National Inventory of Dams the same reservoir is also held by {'; '.join(sure)}."] if sure else []
    if like:
        one = len(like) == 1
        out.append(f"{'; '.join(like)} {'has' if one else 'have'} the same volume on record as this dam, so {'it' if one else 'they'} may hold the same reservoir{' too' if sure else ''}.")
    return " ".join(out)


def says(v: dict, dam_name: str) -> tuple[str, bool]:
    """The question about them, and whether an engineer has to answer it."""
    rows, n = v["found"], v["count"]
    if not rows and n < 2:
        return ("The National Inventory of Dams counts one more structure with this dam, and OpenEAP found none near by in it. It can be a dike or a second dam at the same reservoir, or the count takes in the dam itself. Look along the "
                "reservoir's shore on a map. If there is one, its failure needs a project of its own.", False)
    lists = _held_by(rows) if rows else f"The National Inventory of Dams counts {n} structures at this reservoir, and OpenEAP found no other one near by in it. Ask the owner which they are."
    more = f" The dam's record counts {n} structures in all." if rows and n > len(rows) + 1 else ""
    one = len(rows) == 1
    return (f"{lists}{more} This project computes the failure of {dam_name} alone. If {'that one' if one else 'one of the others'} fails, the water runs down from there, to people whom this plan may not name. Make a project of its own for "
            f"{'it' if one else 'each'} if its failure can reach people, with its own place, height and length and the same reservoir, or confirm that another plan covers {'it' if one else 'them'}.", True)


def left_out(v: dict, dam_name: str) -> str:
    """What the maps of a plan leave out, for its readers. "" where nothing is known to be left out."""
    if not v["found"] and v["count"] < 2:
        return ""
    return (f"The maps in this plan show the failure of {dam_name} alone. " + (_held_by(v["found"]) if v["found"] else f"The National Inventory of Dams counts {v['count']} structures at this reservoir.")
            + " Where another one fails, the water runs down from there, and other people have to be warned than those named here.")


def key(v: dict) -> str:
    """What an approval stands for: it counts no longer when the list changes."""
    return ";".join([str(v["count"]), *sorted(r["nid_id"] or r["name"] or "?" for r in v["found"])])
