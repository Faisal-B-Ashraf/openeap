"""What the flood did at each road, and the two runs of "both ways" joined into one set of results."""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..plain import read_rows, read_yaml, take_away, to_yaml, write_text

OVER_FT = 0.1  # the road counts as under water from this depth
RISEN_FT = 0.5  # and the flood has come when the water stands this much above the stream's everyday flow
NAMES = {"blocked": "with every one of them blocked", "open": "with every one of them open"}
NEAR_FT = 250.0  # a bank can cross the stream so far from where the road map has the crossing
ONE_PLACE_FT = 75.0  # two entries that close are one road, whatever their names
ON_RECORD_FT = 120.0  # the National Bridge Inventory has its bridges a little off: at 140 dams one road stood up to 111 ft apart in it and on the road map


def rows(sid: str, ways: list, pl, look, off: float, zero: float) -> list[dict[str, Any]]:
    """One row for each road: what stood there, the largest flow past it, the water above and below it, and how deep and from when it ran over the road. Levels on the project's
    elevations, times in hours after the breach."""
    out = []
    for w in ways:
        r = w.road
        if r.kind == "dam":  # has a file of its own: other_dams_results
            continue
        above, below = look.beside(w.s, r.crest)
        up, dn, q, deep = pl.wse[:, above].astype(float) - off, pl.wse[:, below].astype(float) - off, look.flow(w.s), depth_over(w, pl, look, off)
        k = _flooded_from(up, w.over)
        through, around = _past_the_bank(w, look, q, dry=k is None)
        out.append({"scenario": sid, "key": r.key, "road": r.name, "river_mile": r.mile, "kind": r.kind, "what": w.said, "by": w.by, "guessed": "; ".join(w.guesses), "road_ft": round(w.over, 1),
                    "peak_flow_cfs": round(float(np.nanmax(q))), "level_above_ft": round(w.over + deep, 1), "level_below_ft": round(float(max(np.nanmax(dn), pl.top[below] - off)), 1),
                    "bed_above_ft": round(float(pl.mesh.low[above]) - off, 1), "bed_fall_ft": round(max(float(pl.mesh.low[above] - pl.mesh.low[below]), 0.0), 1),
                    "over_road_ft": round(max(deep, 0.0), 1), "over_from_hr": "" if k is None else round(float(pl.t_hr[k]) - zero, 2),
                    "through_cfs": through, "around_cfs": around})
    return out


def _flooded_from(up: np.ndarray, over: float) -> Optional[int]:
    """The first output at which the flood stands over a road. Where the stream's everyday flow already does, at a closed road or a very low one, the rise tells the two apart: at mile 10 in South Carolina a plan had a road
    under water from 1:20 on, and the flood there at 10:00. Without such a rise it is the everyday flow's."""
    wet = np.flatnonzero(up >= over + OVER_FT)
    risen = wet[up[wet] >= up[0] + RISEN_FT - 0.01]
    return int((risen if len(risen) else wet)[0]) if len(wet) else None


def depth_over(w, pl, look, off: float) -> float:
    """How far the highest water right above a road stands over it, ft. Less than 0: the road stays dry."""
    i = look.beside(w.s, w.road.crest)[0]
    return float(max(np.nanmax(pl.wse[:, i]), pl.top[i])) - off - w.over


def _past_the_bank(w, look, q: np.ndarray, dry: bool) -> tuple[Any, Any]:
    """What gets past a closed road in 2D without running over it at the stream, cfs: the most that runs through its bank, and at the time of the largest flow what goes around it, where the bank ends or lies lower."""
    if w.how != "wall" or len(w.road.crest) < 2 or not hasattr(look, "across"):
        return "", ""
    through, over = look.across(w.road.crest)
    k = int(np.nanargmax(q))
    return round(max(float(through.max()), 0.0)), round(max(float(q[k] - through[k] - (0.0 if dry else over[k])), 0.0))


def at_road(ways: list, xy: np.ndarray, name: str = "", rail: bool = False) -> Optional[Any]:
    """The way whose road passes this place, for a crossing on the list of places downstream. None where only another road's bank is near: then nobody knows the level of this one. A railroad bridge in Indiana was listed with 17 ft
    of water over it, which was the water over a low road 250 ft further down. At 140 dams 46 of the 775 crossings with a level had that of another road or a dam."""
    from .roads import plain_name

    far = lambda w: float(np.hypot(w.road.at[0] - xy[0], w.road.at[1] - xy[1]))  # noqa: E731
    near = sorted((w for w in ways if w.road.kind != "weir" and far(w) <= NEAR_FT), key=far)
    recorded = lambda x: x.lower().endswith("bridge")  # noqa: E731
    names = lambda x: {q.strip() for q in re.sub(r"\s+bridge$", "", x.lower()).split(" / ")}  # noqa: E731
    me = plain_name(name, rail)

    def same(w) -> bool:
        if w.road.kind in ("road", "railroad") and (w.road.kind == "railroad") != rail:
            return False
        return far(w) <= (ON_RECORD_FT if recorded(me) != recorded(w.road.name) else ONE_PLACE_FT)

    return next((w for w in near if names(me) & names(w.road.name)), None) or next((w for w in near if same(w)), None)


# ------------------------------------------------------------------ both ways


def _read(f: Path) -> list[dict[str, str]]:
    if not f.exists():
        return []
    return read_rows(f)


def _num(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _worse(two: list[dict[str, str]], most: list[str], first: list[str], at_most: dict[str, str]) -> dict[str, str]:
    """One row out of two for the same place: the largest of `most`, the earliest of `first`, and each column of `at_most` from the row that has the larger value of the column named there."""
    out = dict(two[0])
    for k in most + first:
        v = [(x, r[k]) for r in two if np.isfinite(x := _num(r.get(k)))]
        if v:
            out[k] = (max if k in most else min)(v, key=lambda q: q[0])[1]
    for k, by in at_most.items():
        out[k] = max(two, key=lambda r: np.nan_to_num(_num(r.get(by)), nan=-1e9)).get(k, "")
    return out


def _join_rows(a: list[dict], b: list[dict], key: tuple[str, ...], **how) -> list[dict]:
    other = {tuple(r[k] for k in key): r for r in b}
    out = [_worse([r, other.pop(tuple(r[k] for k in key), r)], **how) for r in a]
    return out + list(other.values())


def _write(f: Path, r: list[dict]) -> None:
    if not r:
        return
    with open(f, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(r[0]))
        w.writeheader()
        w.writerows(r)


def _union(a: dict, b: dict) -> dict:
    import shapely
    from shapely.geometry import mapping, shape

    feats = []
    for river in (True, False):
        g = [shapely.make_valid(shape(f["geometry"])) for d in (a, b) for f in d.get("features", []) if bool(f["properties"].get("from_river", True)) == river]
        if not g:
            continue
        u = shapely.union_all(g)
        if not river and feats:  # what the river floods in one of the runs is the river's
            u = shapely.difference(u, shape(feats[0]["geometry"]))
        parts = [p for p in shapely.get_parts(u) if p.geom_type == "Polygon" and p.area > 0]
        if not parts:
            continue
        u = shapely.multipolygons(parts)
        lat = u.centroid.y
        ft = 364567.2 * np.array([np.cos(np.radians(lat)), 1.0])
        first = next(f for d in (a, b) for f in d.get("features", []))
        feats.append({"type": "Feature", "properties": {**first["properties"], "acres": round(float(shapely.transform(u, lambda x: x * ft).area) / 43560, 1), "from_river": river}, "geometry": mapping(u)})
    return {"type": "FeatureCollection", "features": feats}


def _open_ends(lines: list[dict], flood: dict) -> list[dict]:
    """Where the joined flood goes on past the model: the lines of both runs, without those inside the other run's flood, and one for each place."""
    import shapely
    from shapely.geometry import shape

    inside = shapely.union_all([shapely.make_valid(shape(f["geometry"])) for f in flood["features"]]).buffer(-1e-4)  # 30 ft or so
    out: list[dict] = []
    for f in sorted(lines, key=lambda f: -f["properties"]["length_ft"]):
        g = shape(f["geometry"])
        if inside.contains(g.interpolate(0.5, normalized=True)):
            continue
        same = next((x for x in out if g.interpolate(0.5, normalized=True).distance(shape(x["geometry"])) < 1e-3), None)
        if same is None:
            out.append({**f, "properties": dict(f["properties"])})
        else:
            for k in ("depth_ft", "rise_ft"):
                same["properties"][k] = max((q for q in (same["properties"][k], f["properties"][k]) if q is not None), default=None)
    return out


def join(out: Path, cases: list[str]) -> dict:
    """The results of the runs in out/<case> as one: at every place the deeper water, the larger flow, the earlier arrival and the longer flooding of the two, and all the ground that either floods.
    Returns the summary by scenario."""
    dirs = [out / c for c in cases]
    for f in out.iterdir():
        if f.is_file():
            take_away(f)
    prof = [_read(d / "profiles.csv") for d in dirs]
    _write(out / "profiles.csv", _join_rows(*prof, ("scenario", "xs"), most=["peak_flow_cfs", "peak_wse_ft", "max_depth_ft", "duration_hr"], first=["arrival_hr"], at_most={"peak_hr": "peak_wse_ft"}))
    _write(out / "structures.csv", _join_rows(*[_read(d / "structures.csv") for d in dirs], ("scenario", "structure"), most=["max_depth_ft"], first=["arrival_hr"], at_most={"peak_hr": "max_depth_ft"}))
    for name in ("roads.csv", "other_dams.csv"):
        _write(out / name, [{"run": c, **r} for c, d in zip(cases, dirs) for r in _read(d / name)])
    meta = [read_yaml(d / "model.yaml") for d in dirs]
    summary: dict[str, Any] = {}
    for sid in meta[0]["summary"]:
        s = [m["summary"][sid] for m in meta if sid in m["summary"]]
        big = max(range(len(s)), key=lambda i: s[i]["peak_dam_flow_cfs"])
        shutil.copy2(dirs[big] / f"hydrograph_{sid}.csv", out / f"hydrograph_{sid}.csv")
        two = _union(*[json.loads((d / f"inundation_{sid}.geojson").read_text(encoding="utf-8")) for d in dirs])
        write_text(out / f"inundation_{sid}.geojson", json.dumps(two))
        ends = _open_ends([f for d in dirs if (d / f"goes_on_{sid}.geojson").exists() for f in json.loads((d / f"goes_on_{sid}.geojson").read_text(encoding="utf-8"))["features"]], two)
        if ends:
            write_text(out / f"goes_on_{sid}.geojson", json.dumps({"type": "FeatureCollection", "features": ends}))
        x = dict(s[big])
        for k in ("volume_error_pct", "ws_error_ft", *(f"unsolved_{y}" for y in ("pct", "ft", "spread_pct", "places", "top_ft"))):
            v = [q[k] for q in s if q.get(k) is not None]
            if v or k in x:
                x[k] = max(v, key=abs) if v else None
        x["peak_pool_ft"] = max(q["peak_pool_ft"] for q in s)
        x["flooded_acres"] = round(sum(f["properties"]["acres"] for f in two["features"]), 1)
        x["banks"] = [b for q in s for b in q.get("banks") or []]
        x["runs"] = {c: {k: q[k] for k in ("peak_dam_flow_cfs", "flooded_acres", "volume_error_pct")} for c, q in zip(cases, s)}
        summary[sid] = x
    notes = [str(m.get("notes") or "") for m in meta]
    said = (f"Every flood was run twice, {NAMES['blocked']} and {NAMES['open']} (for the roads where you asked for both). At each place these results are the worse of the two: the deeper water, the larger "
            "flow, the earlier arrival and the longer flooding. ")
    write_text(out / "model.yaml", to_yaml({**meta[0], "notes": said + " ".join(f"Run {c}: {n}" for c, n in zip(cases, notes)), "summary": summary}))
    return summary


__all__ = ["at_road", "join", "rows"]
