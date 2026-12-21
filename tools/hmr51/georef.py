"""Georeference an HMR-51 PMP figure page (LCC-like: straight converging meridians, concentric parallels)."""
import numpy as np, json, sys

def fit(top, bot, ytop, ybot, left, right, xleft, xright):
    # top/bot: {lon: x}; left/right: {lat: y}
    lons = sorted(set(top) & set(bot))
    # lines through (top[lon], ytop) and (bot[lon], ybot); least-squares apex
    A, b = [], []
    for L in lons:
        x1, y1, x2, y2 = top[L], ytop, bot[L], ybot
        # line normal form: (y2-y1) x - (x2-x1) y = (y2-y1) x1 - (x2-x1) y1
        n = np.array([y2 - y1, -(x2 - x1)]); n = n / np.linalg.norm(n)
        A.append(n); b.append(n @ np.array([x1, y1]))
    A, b = np.array(A), np.array(b)
    apex, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = A @ apex - b
    ax, ay = apex
    ang = {L: np.arctan2(bot[L] - ax, ybot - ay) for L in lons}
    Ls = np.array(lons, float); As = np.array([ang[L] for L in lons])
    c1, c0 = np.polyfit(Ls, As, 1)
    angres = As - (c1 * Ls + c0)
    pts = []
    for lat, y in left.items():
        pts.append((lat, np.hypot(xleft - ax, y - ay)))
    for lat, y in right.items():
        pts.append((lat, np.hypot(xright - ax, y - ay)))
    la = np.array([p[0] for p in pts], float); R = np.array([p[1] for p in pts])
    rc = np.polyfit(la, R, 2)
    rres = R - np.polyval(rc, la)
    return {"apex": [float(ax), float(ay)], "ang": [float(c1), float(c0)], "r": [float(v) for v in rc],
            "apex_resid_px": float(np.abs(res).max()), "ang_resid_deg": float(np.degrees(np.abs(angres).max())),
            "r_resid_px": float(np.abs(rres).max())}

def to_px(g, lon, lat):
    ax, ay = g["apex"]; c1, c0 = g["ang"]
    phi = c1 * lon + c0
    r = np.polyval(g["r"], lat)
    return ax + r * np.sin(phi), ay + r * np.cos(phi)
