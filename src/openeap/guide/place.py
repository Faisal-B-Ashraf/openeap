"""Where does the dam stand: at the point given for it, or where the lidar shows a crest? The research looks everything up at the lidar's place when the two are far apart and the lidar is
clear; here the project follows it, and the engineer is asked which place is the dam."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from .. import cascade as C
from ..research import place as PL
from .catalog import Requirement
from .engine import Draft, ItemState, _CascadeView, today

PATH = "dam.place"
WAS = "moved by the lidar search, before: "
PICTURE = "place.png"
THEIRS_FT = 600.0  # another dam's point in the inventory this close to a crest means that dam


def settle(draft: Draft, ev) -> str:
    """After a research run that went by the lidar's place, the project's dam stands there too. Returns a line for the page when something changed."""
    v = PL.known(ev)
    lat, lon = draft.get("dam.latitude"), draft.get("dam.longitude")
    if not v or v.get("used") != "lidar" or lat is None or lon is None or PL.far_ft(v["middle"], (lon, lat)) < 1.0:
        return ""
    draft.sources.setdefault(PATH, WAS + draft.sources.get("dam.latitude", ""))
    _put(draft, v["middle"], f"research: USGS 3DEP lidar, the middle of the dam's crest, {v['off_ft']:,} ft from the point given before ({today()})")
    return f"Place of the dam: {v['middle'][1]:.5f}, {v['middle'][0]:.5f}, the crest that the lidar shows {v['off_ft']:,} ft from the point given for it"


def _put(draft: Draft, q, source: str) -> None:
    for path, value in zip(("dam.longitude", "dam.latitude"), q):
        draft.record(path, value, source)


def _before(draft: Draft) -> str:
    """The recorded source of the point that was given, also after the lidar search has moved it."""
    was = draft.sources.get(PATH, "")
    return was[len(WAS):] if was.startswith(WAS) else draft.sources.get("dam.latitude", "")


def places(v: dict) -> list[dict]:
    """The dams that the lidar shows near the point, the likeliest first."""
    return [v, *(v.get("others") or [])]


def _where(v: dict, q: dict) -> str:
    return f"{q['off_ft']:,} ft {PL.toward(v['point'], q['middle'])} of it"


def map_link(q) -> str:
    """A web map with a pin at [lon, lat]."""
    return f"https://www.google.com/maps/search/?api=1&query={q[1]:.6f}%2C{q[0]:.6f}"


def _shows(q: dict) -> str:
    water = f", with water at {q['water_ft']:,.1f} ft behind it" if q.get("water_ft") is not None else ""
    of = f"{q['by_ft']:,.0f} ft" if q.get("by_ft") else "the dam's length"
    return f"a crest at {q['crest_ft']:,.1f} ft NAVD88, level over {q['crest_share'] * 100:.0f}% of {of}, from which the ground falls {q['drop_ft']:,.0f} ft{water}"


def _theirs(q: dict, known: list[dict]) -> str:
    """Which other dam on the list stands at one of the places: the one whose own point lies closer to the crest there than the point given for this dam does."""
    near = [(PL.off_line_ft(q, float(r["longitude"]), float(r["latitude"])), str(r.get("name") or r["key"]), r) for r in known if r.get("latitude") is not None and r.get("longitude") is not None]
    d, name, r = min(near, key=lambda x: x[0], default=(math.inf, "", {}))
    if d > min(THEIRS_FT, q["off_ft"]):
        return ""
    return f". That is where {name} stands, another dam {'that was entered' if r.get('by_hand') else 'in the inventory'}"


def question(draft: Draft, ev) -> list[ItemState]:
    """The question, when the lidar shows the dam away from the point given for it."""
    v = PL.known(ev)
    if not v or not v.get("clear") or v.get("off_ft", 0) <= PL.OFF_FT:
        return []
    typed = _before(draft).startswith(("user:", "file:", "document:", "chat:"))
    who = "The point that you entered" if typed else "The National Inventory of Dams" if draft.get("dam.nid_id") else "The point given for the dam"
    given, seen = v["point"], places(v)
    verb = "puts the dam" if who.startswith("The National") else "is"
    marks = ["**The lidar's place**"] if len(seen) == 1 else [f"**Place {i}**" for i in range(1, len(seen) + 1)]
    known = C.rows(_CascadeView(draft), ev)
    spots = " ".join(f"{m}, {_where(v, q)}, at [{q['middle'][1]:.5f}, {q['middle'][0]:.5f}]({map_link(q['middle'])}): {_shows(q)}{_theirs(q, known)}." for m, q in zip(marks, seen))
    req = Requirement(
        path=PATH, group="Dam", kind="pick", need="recommended", label="Which place is the dam?", used_by=["research", "hydrology", "breach", "hydraulics", "eap"],
        choices=[*(["The lidar's place"] if len(seen) == 1 else [f"Place {i}" + (" (likeliest)" if i == 1 else "") for i in range(1, len(seen) + 1)]), "The point given"],
        why=(f"{who} {verb} at [{given[1]:.5f}, {given[0]:.5f}]({map_link(given)}). The lidar shows no dam of this size there. It shows " + ("one nearby" if len(seen) == 1 else f"{len(seen)} on the same stream")
             + f". {spots}\n\nThe watershed, the river below the dam, the crest elevation, the breach and the maps all start from this place."),
        get="Open the places on the map and look which one is the dam.",
        fallback={"kind": "none", "text": f"Until you decide, OpenEAP goes by {'the lidar' if v.get('used') == 'lidar' else 'the point given'}."})
    said = draft.get(PATH)
    if said:
        msg = "The dam stands where the lidar shows it." if said == "lidar" else "The dam stands at the point given, not where the lidar shows a crest."
        return [ItemState(req, "done", req.choices[0] if said == "lidar" else req.choices[-1], draft.sources.get(PATH, "project.yaml"), req.need, msg)]
    return [ItemState(req, "conflict", None, "", req.need, f"Everything was looked up at {'the lidar' if v.get('used') == 'lidar' else 'the point given'}"
                      + ("'s place." if v.get("used") == "lidar" and len(seen) == 1 else "'s place 1." if v.get("used") == "lidar" else ".") + " Is that the dam?")]


def answer(draft: Draft, pick: int, why: Optional[str] = None) -> None:
    """Record which of the question's places is the dam, and put it there. `stale` then says whether the research has to run again."""
    v = PL.known(draft.evidence())
    if v is None:
        raise ValueError("The research has not looked for the dam yet.")
    old, seen, day = _before(draft), places(v), f"({today()})"
    if pick >= len(seen):
        _put(draft, v["point"], old if "kept in guided setup" in old else f"{old or 'the point given'}, kept in guided setup {day}")
    else:
        _put(draft, seen[pick]["middle"], f"research: USGS 3DEP lidar, the middle of the dam's crest, chosen in guided setup {day}")
    # another crest than the one the research went by: from now on that is the point given
    draft.record(PATH, "lidar" if pick == 0 else "given", f"user: decided in guided setup {day}" + (f". {why.strip()}" if why and why.strip() else ""))


def note(draft: Draft) -> str:
    return draft.sources.get(PATH, "").partition("). ")[2] if draft.get(PATH) else ""


def stale(draft: Draft) -> bool:
    """Whether the research looked everything up at another place than the one chosen."""
    v, lat, lon = PL.known(draft.evidence()), draft.get("dam.latitude"), draft.get("dam.longitude")
    if not v or not draft.get(PATH) or lat is None or lon is None:
        return False
    return PL.far_ft(v["middle"] if v.get("used") == "lidar" else v["point"], (lon, lat)) > 1.0


# ------------------------------------------------------------------ the picture beside the question

def picture(draft: Draft, ev, getter=None) -> Optional[Path]:
    """The point given and the crests that the lidar shows, drawn on the aerial photo, saved beside the facts. None when there is no photo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..eap import imagery

    v = PL.known(ev)
    if v is None or not ev.path:
        return None
    seen = places(v)
    kx, ky = 111_320 * math.cos(math.radians(v["point"][1])) / PL.FT, 111_320 / PL.FT
    xy = lambda q: np.array([(q[0] - v["point"][0]) * kx, (q[1] - v["point"][1]) * ky])  # noqa: E731
    pts = np.array([np.zeros(2), *(xy(p) for q in seen for p in PL.crest(q))])
    mid, r = (pts.min(axis=0) + pts.max(axis=0)) / 2, max(float((pts.max(axis=0) - pts.min(axis=0)).max()) * 0.62, 500.0)
    box = (v["point"][0] + (mid[0] - r) / kx, v["point"][1] + (mid[1] - r) / ky, v["point"][0] + (mid[0] + r) / kx, v["point"][1] + (mid[1] + r) / ky)
    img, credit, _ = imagery.fetch(box, 1000, 1000, draft.get("dam.state"), Path(ev.path).parent / "cache", **({"getter": getter} if getter else {}))
    if img is None:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 6.6), dpi=140)
    ax.imshow(img, extent=(mid[0] - r, mid[0] + r, mid[1] - r, mid[1] + r), interpolation="bilinear")
    for i, q in enumerate(seen):
        line, m = [xy(p) for p in PL.crest(q)], xy(q["middle"])
        a, dn = line[0], np.array(PL.down(q))
        ax.plot(*zip(*line), color="#ffd400", lw=3.2, solid_capstyle="butt")
        ax.annotate("", m + 0.16 * r * dn, m, arrowprops={"arrowstyle": "-|>", "color": "#ffd400", "lw": 2.0})
        ax.annotate("The lidar's place" if len(seen) == 1 else f"Place {i + 1}", a, xytext=(6, 6), textcoords="offset points", color="black", fontsize=9, bbox={"boxstyle": "round,pad=0.25", "fc": "#ffd400", "ec": "none"})
    ax.plot(0, 0, marker="o", ms=11, mfc="none", mec="#ff2d2d", mew=2.6)
    ax.annotate("The point given", (0, 0), xytext=(10, -14), textcoords="offset points", color="white", fontsize=9, bbox={"boxstyle": "round,pad=0.25", "fc": "#c81e1e", "ec": "none"})
    step = next(s for s in (100, 200, 500, 1000, 2000, 5000) if s > 0.3 * r)
    ax.plot([mid[0] - 0.92 * r, mid[0] - 0.92 * r + step], [mid[1] - 0.92 * r] * 2, color="white", lw=4)
    ax.text(mid[0] - 0.92 * r, mid[1] - 0.88 * r, f"{step:,} ft", color="white", fontsize=9)
    ax.set(xlim=(mid[0] - r, mid[0] + r), ylim=(mid[1] - r, mid[1] + r))
    ax.axis("off")
    fig.text(0.02, 0.008, f"Arrows point downstream. North is up. {credit}", fontsize=6.5)
    fig.subplots_adjust(0, 0.03, 1, 1)
    f = Path(ev.path).parent / PICTURE
    fig.savefig(f)
    plt.close(fig)
    return f
