"""The notification flowcharts, one for each emergency level: who calls whom, and in what order.

They are read in an emergency, so a chart is as wide as the text of a page and its letters keep their size on paper. The first to call stands at the left, and the numbers say in what order each
one calls the next (FEMA P-64 (2013) asks for the order of the calls, and for the names, positions and telephone numbers)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.textpath import TextPath

LEVEL_TITLES = {
    1: "Emergency Level 1: Non-failure / unusual event (slowly developing)",
    2: "Emergency Level 2: Potential dam failure (situation developing)",
    3: "Emergency Level 3: Urgent; dam failure imminent or in progress",
}
LEVEL_COLORS = {1: "#2b6cb0", 2: "#c05621", 3: "#c53030"}
WIDE = 6.5  # in, as the text of a page
EDGE, AHEAD, GAP, PAD = 0.03, 0.55, 0.16, 0.1  # at the sides, between two columns, between two boxes, inside a box
NO_BREAK, MISSING = "\u00a0", "PHONE MISSING"


def tree(contacts, level: int) -> list[list]:
    cs = [c for c in contacts if level in c.levels]
    by_role = {c.role: c for c in cs}
    notified = {r for c in cs for r in c.notifies if r in by_role}
    roots = [c for c in cs if c.role not in notified]
    tiers, seen, cur = [], set(), roots
    while cur:
        tiers.append(cur)
        seen.update(c.role for c in cur)
        nxt = []
        for c in cur:
            for r in c.notifies:
                if r in by_role and r not in seen and by_role[r] not in nxt:
                    nxt.append(by_role[r])
        cur = nxt
    return tiers


@lru_cache(maxsize=4096)
def _wide(text: str, size: float, weight: str) -> float:
    """How wide a text prints, in."""
    return TextPath((0, 0), text, size=size, prop=FontProperties(weight=weight)).get_extents().width / 72 if text.strip() else 0.0


def _lines(text: str, size: float, weight: str, room: float) -> list[tuple[str, float, str]]:
    """A text in lines that fit the room; a single word that is wider is set smaller. A no-break space holds two words together."""
    out: list[str] = []
    for word in filter(None, text.split(" ")):
        if out and _wide(f"{out[-1]} {word}", size, weight) <= room:
            out[-1] += " " + word
        else:
            out.append(word)
    return [(x, size * min(1.0, room / max(_wide(x, size, weight), 1e-6)), weight) for x in out]


def _says(c, room: float, also: list[str]) -> list[tuple[str, float, str]]:
    """What stands in somebody's box. also: those that somebody before them on the chart calls, too, so that no arrow goes there."""
    said = _lines(c.role, 10.5, "bold", room) + _lines(c.organization or "", 9.5, "normal", room) + _lines(c.name or "", 9.5, "normal", room)
    said += _lines(" ".join((c.phone or MISSING).split()).replace(" ", NO_BREAK), 13.0, "bold", room)
    if getattr(c, "alt_phone", None):
        said += _lines(f"or {c.alt_phone}".replace(" ", NO_BREAK), 11.0, "bold", room)
    return said + (_lines("Also calls " + " and ".join(also), 8.5, "normal", room) if also else [])


def draw(contacts, level: int, path: Path, dam_name: str) -> Path:
    tiers, color = tree(contacts, level), LEVEL_COLORS[level]
    wide = min(2.3, (WIDE - 2 * EDGE - AHEAD * (len(tiers) - 1)) / max(len(tiers), 1))
    column = {c.role: i for i, t in enumerate(tiers) for c in t}
    calls: dict[str, list[str]] = {r: [] for r in column}
    called: set[str] = set()
    for t in tiers:
        for c in t:
            calls[c.role] = [r for r in dict.fromkeys(c.notifies) if column.get(r) == column[c.role] + 1 and r not in called]
            called.update(calls[c.role])
    says = {c.role: _says(c, wide - 2 * PAD, [r for r in dict.fromkeys(c.notifies) if r in column and r not in calls[c.role]]) for t in tiers for c in t}
    high = {r: 2 * PAD + sum(1.3 * s / 72 for _, s, _ in q) for r, q in says.items()}

    at: dict[str, float] = {}  # the middle of each box, counted down from the first one's top

    def place(role: str, top: float) -> float:
        """Puts a box beside those that it calls, and says where the next one may begin."""
        below = top
        for r in calls[role]:
            below = place(r, below)
        at[role] = (at[calls[role][0]] + at[calls[role][-1]]) / 2 if calls[role] else top + high[role] / 2
        over = top - (at[role] - high[role] / 2)  # higher than all that it calls together
        if over > 1e-9:
            for r in _all(role):
                at[r] += over
            below += over
        return max(below, at[role] + high[role] / 2 + GAP)

    def _all(role: str) -> list[str]:
        return [role, *(q for r in calls[role] for q in _all(r))]

    end = 0.0
    for c in tiers[0] if tiers else ():
        end = place(c.role, end)
    title = _lines(f"{dam_name}: Notification Flowchart".replace("Notification Flowchart", f"Notification{NO_BREAK}Flowchart"), 13.0, "bold", WIDE)
    band = 0.12 + 0.24 * len(title)
    head, foot = band + 0.62, 0.45
    tall = head + max(end, 0.6) + foot
    fig = plt.figure(figsize=(WIDE, tall))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDE)
    ax.set_ylim(tall, 0)
    ax.axis("off")
    for i, (text, size, _) in enumerate(title):
        ax.text(WIDE / 2, 0.16 + 0.24 * i, text, ha="center", va="center", fontsize=size, weight="bold")
    ax.add_patch(Rectangle((0, band), WIDE, 0.4, fc=color, ec="none"))
    ax.text(WIDE / 2, band + 0.2, LEVEL_TITLES[level], ha="center", va="center", fontsize=min(12.0, 12.0 * (WIDE - 0.3) / _wide(LEVEL_TITLES[level], 12.0, "bold")), weight="bold", color="white")
    left = [(WIDE - wide * len(tiers) - AHEAD * (len(tiers) - 1)) / 2 + i * (wide + AHEAD) for i in range(len(tiers))]
    for role, x in ((c.role, left[i]) for i, t in enumerate(tiers) for c in t):
        y = head + at[role]
        for n, r in enumerate(calls[role], 1):
            x0, x1, y1 = x + wide, left[column[r]], head + at[r]
            half = (x0 + x1) / 2 - 0.05
            ax.plot([x0, half, half, x1 - 0.2], [y, y, y1, y1], color="#444", lw=1.3, solid_joinstyle="round", zorder=1)
            ax.add_patch(Circle((x1 - 0.12, y1), 0.1, fc=color, ec="none", zorder=3))
            ax.text(x1 - 0.12, y1, str(n), ha="center", va="center", fontsize=9, weight="bold", color="white", zorder=4)
        ax.add_patch(FancyBboxPatch((x, y - high[role] / 2), wide, high[role], boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=color, lw=1.6, zorder=2))
        line = y - high[role] / 2 + PAD
        for text, size, weight in says[role]:
            ax.text(x + wide / 2, line + 0.65 * size / 72, text, ha="center", va="center", fontsize=size, weight=weight, color="red" if text == MISSING.replace(" ", NO_BREAK) else "black", zorder=3)
            line += 1.3 * size / 72
    if tiers:
        ax.text(WIDE / 2, tall - 0.2, "Call in the order of the numbers. If nobody answers, call the next one and try again later.", ha="center", va="center", fontsize=8.5, color="#333")
    else:  # a colored bar with nothing under it says nothing
        ax.text(WIDE / 2, head + 0.3, "Nobody on the list of contacts is called at this level." if contacts else "Nobody to call has been entered yet (Guided setup, Notification contacts).", ha="center", va="center", fontsize=10.5, color="red")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
