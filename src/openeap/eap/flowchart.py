"""Notification flowchart drawing (one chart per emergency level)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LEVEL_TITLES = {
    1: "Emergency Level 1: Non-failure / unusual event (slowly developing)",
    2: "Emergency Level 2: Potential dam failure (situation developing)",
    3: "Emergency Level 3: Urgent; dam failure imminent or in progress",
}
LEVEL_COLORS = {1: "#2b6cb0", 2: "#c05621", 3: "#c53030"}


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


def draw(contacts, level: int, path: Path, dam_name: str) -> Path:
    tiers = tree(contacts, level)
    width = max((len(t) for t in tiers), default=1)
    fig_w = max(8.5, 3.3 * width + 0.6)
    fig_h = 1.6 + 1.55 * max(len(tiers), 1)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    color = LEVEL_COLORS[level]
    ax.text(fig_w / 2, fig_h - 0.35, f"{dam_name}: Notification Flowchart", ha="center", va="center", fontsize=13, weight="bold")
    ax.text(fig_w / 2, fig_h - 0.75, LEVEL_TITLES[level], ha="center", va="center", fontsize=10.5, color=color, weight="bold")
    pos = {}
    bw, bh = min(2.9, 0.92 * fig_w / (width + 1)), 1.0
    for i, tier in enumerate(tiers):
        y = fig_h - 1.7 - i * 1.55
        n = len(tier)
        for j, c in enumerate(tier):
            x = fig_w * (j + 1) / (n + 1)
            pos[c.role] = (x, y)
            ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0.03",
                                        fc="white", ec=color, lw=1.6))
            lines = [c.role, c.organization, c.name or "", c.phone or "PHONE MISSING"]
            ax.text(x, y + 0.27, lines[0], ha="center", va="center", fontsize=8.5, weight="bold")
            ax.text(x, y + 0.06, lines[1][:38], ha="center", va="center", fontsize=7.5)
            if lines[2]:
                ax.text(x, y - 0.14, lines[2][:38], ha="center", va="center", fontsize=7.5)
            ax.text(x, y - 0.34, lines[3], ha="center", va="center", fontsize=8,
                    color="red" if not c.phone else "black")
    for tier in tiers:
        for c in tier:
            for r in c.notifies:
                if r in pos and c.role in pos and pos[r][1] < pos[c.role][1]:
                    (x0, y0), (x1, y1) = pos[c.role], pos[r]
                    ax.annotate("", xy=(x1, y1 + bh / 2), xytext=(x0, y0 - bh / 2),
                                arrowprops=dict(arrowstyle="->", color="#444", lw=1.1))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
