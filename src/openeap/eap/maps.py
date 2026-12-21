"""Inundation map figures from RAS Mapper boundaries (GeoJSON, WGS84)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon


def _rings(geom: dict):
    t = geom["type"]
    if t == "Polygon":
        yield geom["coordinates"][0]
    elif t == "MultiPolygon":
        for poly in geom["coordinates"]:
            yield poly[0]


def draw(project, scenario_id: str, label: str, geojson: dict | None, path: Path, synthetic: bool = False,
         structure_results: dict | None = None) -> Path:
    d = project.dam
    fig, ax = plt.subplots(figsize=(8.5, 11))
    xs, ys = [d.longitude], [d.latitude]
    if geojson:
        feats = geojson["features"] if geojson.get("type") == "FeatureCollection" else [geojson]
        for f in feats:
            for ring in _rings(f["geometry"]):
                ax.add_patch(MplPolygon(ring, closed=True, fc="#63b3ed", ec="#2b6cb0", alpha=0.55, lw=0.8))
                xs += [p[0] for p in ring]
                ys += [p[1] for p in ring]
    for s in project.downstream:
        xs.append(s.longitude)
        ys.append(s.latitude)
        r = (structure_results or {}).get(s.name)
        if s.kind == "buildings" and not r:  # groups of buildings: a dot sized by the count, no label
            ax.plot(s.longitude, s.latitude, "o", color="#744210", ms=3 + min((s.count or 1) ** 0.5, 9), alpha=0.7)
            continue
        mark = {"road crossing": "|", "railroad crossing": "+"}.get(s.kind, "s")
        ax.plot(s.longitude, s.latitude, mark, color="#2d3748", ms=7 if mark != "s" else 5, mew=2)
        txt = s.name
        if r:
            txt += f"\n  depth {r.get('max_depth_ft', 0):.1f} ft, arrival {r.get('arrival_hr', 0):.2f} hr"
        ax.annotate(txt, (s.longitude, s.latitude), xytext=(6, 4), textcoords="offset points", fontsize=7)
    ax.plot(d.longitude, d.latitude, marker="^", color="red", ms=12, label=d.name)
    pad = 0.01
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect(1.0 / math.cos(math.radians(d.latitude)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{d.name}: Inundation Map\n{label}", fontsize=12)
    ax.grid(alpha=0.25)
    # north arrow and approximate scale bar
    ax.annotate("N", xy=(0.94, 0.95), xytext=(0.94, 0.88), xycoords="axes fraction", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="k"), fontsize=11, weight="bold")
    x0, y0 = ax.get_xlim()[0] + 0.004, ax.get_ylim()[0] + 0.004
    one_mi_deg = 1.0 / (69.17 * math.cos(math.radians(d.latitude)))
    ax.plot([x0, x0 + one_mi_deg], [y0, y0], "k-", lw=3)
    ax.text(x0 + one_mi_deg / 2, y0 + 0.002, "1 mile", ha="center", fontsize=8)
    if not geojson:
        ax.text(0.5, 0.5, "INUNDATION BOUNDARY NOT PROVIDED", transform=ax.transAxes, ha="center", color="red", fontsize=16)
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC DEMO DATA\nNOT AN ENGINEERING RESULT", transform=ax.transAxes, ha="center",
                va="center", fontsize=26, color="red", alpha=0.25, rotation=30, weight="bold")
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.5, 0.01, "Boundaries from engineer-supplied HEC-RAS results. Base layers omitted; overlay on a basemap for distribution.",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
