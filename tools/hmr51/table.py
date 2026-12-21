import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from grid import inverse
p = sys.argv[1]
lab = np.load(f'work/iso{p}_lab.npy'); meta = json.load(open(f'work/iso{p}.json'))
inv = json.load(open(f'fits/inv{p}.json'))
rows = []
for i in meta["keep"]:
    ys, xs = np.nonzero(lab == i)
    lo, la = inverse(inv, xs.astype(float), ys.astype(float))
    cross = {}
    for m in (-103, -99, -95, -90, -85, -80, -77, -75, -72, -70, -68):
        s = np.abs(lo - m) < 0.08
        cross[m] = round(float(la[s].mean()), 2) if s.any() else None
    rows.append((i, round(float(lo.min()), 1), round(float(lo.max()), 1), round(float(la.min()), 1), round(float(la.max()), 1), cross))
rows.sort(key=lambda r: -(r[5][-90] if r[5][-90] is not None else (r[5][-75] or 99) + 100))
print("comp  lon_min lon_max lat_min lat_max | lat at -103 -99 -95 -90 -85 -80 -77 -75 -72 -70 -68")
for r in rows:
    print(f"{r[0]:5d} {r[1]:7} {r[2]:7} {r[3]:6} {r[4]:6} | " + " ".join(f"{v if v is not None else '-':>6}" for v in r[5].values()))
