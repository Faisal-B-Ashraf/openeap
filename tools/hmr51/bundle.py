"""Combine the six digitized HMR-51 24-hour grids into src/openeap/config/hmr51_24hr.csv.

Run from the folder that holds the per-figure grids written by grid.py:
    python bundle.py ../../src/openeap/config/hmr51_24hr.csv
"""
import sys

import numpy as np

FIGS = [("f20_24h_10.csv", 10, 20, 50), ("f25_24h_200.csv", 200, 25, 55), ("f30_24h_1000.csv", 1000, 30, 60),
        ("f35_24h_5000.csv", 5000, 35, 65), ("f40_24h_10000.csv", 10000, 40, 70), ("f45_24h_20000.csv", 20000, 45, 75)]

grids = []
for f, *_ in FIGS:
    d = np.genfromtxt(f, delimiter=",", names=True)
    grids.append({(round(float(lo), 2), round(float(la), 2)): (float(v), int(b), int(s))
                  for lo, la, v, b, s in zip(d["lon"], d["lat"], d["pmp_in"], d["beyond_last_isohyet"], d["stippled"])})
keys = sorted(set.intersection(*[set(g) for g in grids]), key=lambda k: (k[1], k[0]))
out = sys.argv[1]
with open(out, "w", newline="\n") as fh:
    fh.write("# NOAA Hydrometeorological Report No. 51 (1978), all-season PMP east of the 105th meridian, 24-hour duration.\n")
    fh.write("# Digitized by OpenEAP from https://www.weather.gov/media/owp/hdsc_documents/PMP/HMR51.pdf\n")
    fh.write("# (100 pages, SHA-256 00cc7e53271695b4c76d7daac50d803c2a7252714ace1d922d04521ffdfd9a7a).\n")
    fh.write("# Columns p10..p20000: PMP depth (in) for 10, 200, 1000, 5000, 10000 and 20000 sq mi, read from\n")
    fh.write("# " + ", ".join(f"Fig {fig} (report p. {pg})" for _, _, fig, pg in FIGS) + ".\n")
    fh.write("# Grid: every 0.25 degree. Between isohyets the depth is interpolated by distance to the two nearest lines.\n")
    fh.write("# beyond: bit i set (i = 0 for 10 sq mi ... 5 for 20000 sq mi) where the point lies beyond the last isohyet\n")
    fh.write("#   on that map (the value of the nearest isohyet is held; offshore, Canada, Mexico and map edges).\n")
    fh.write("# stippled: 1 where any map is stippled: HMR-51 Sec 1.4.2, terrain effects not evaluated, estimates may be deficient.\n")
    fh.write("# Method and checks: tools/hmr51/README.md\n")
    fh.write("lon,lat,p10,p200,p1000,p5000,p10000,p20000,beyond,stippled\n")
    for k in keys:
        vals = [g[k] for g in grids]
        beyond = sum(1 << i for i, v in enumerate(vals) if v[1])
        st = int(any(v[2] for v in vals))
        fh.write(f"{k[0]:g},{k[1]:g}," + ",".join(f"{v[0]:g}" for v in vals) + f",{beyond},{st}\n")
print(len(keys), "points written to", out)
