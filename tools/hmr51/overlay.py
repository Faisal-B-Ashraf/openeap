import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from grid import forward
page, gfile, invfile, csv, out = sys.argv[1:6]
pts = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
crop = json.loads(sys.argv[7]) if len(sys.argv) > 7 else None
g, inv = json.load(open(gfile)), json.load(open(invfile))
d = np.genfromtxt(csv, delimiter=",", names=True)
X, Y = forward(inv, g, d["lon"], d["lat"])
img = np.array(Image.open(page).convert("L"))
fig = plt.figure(figsize=(img.shape[1] / 100, img.shape[0] / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.axis("off")
ok = d["beyond_last_isohyet"] == 0
lv = np.arange(float(sys.argv[8]) if len(sys.argv) > 8 else 16, 50, float(sys.argv[9]) if len(sys.argv) > 9 else 2)
cs = ax.tricontour(X[ok], Y[ok], d["pmp_in"][ok], levels=lv, colors="red", linewidths=1.2)
ax.clabel(cs, fmt="%g", fontsize=9)
ax.scatter(X[~ok], Y[~ok], s=1, c="orange")
for name, (lon, lat) in pts.items():
    x, y = forward(inv, g, np.array(lon), np.array(lat))
    ax.plot(x, y, "b+", ms=20, mew=2); ax.text(x + 10, y - 10, name, color="blue", fontsize=12)
fig.savefig(out, dpi=100)
if crop:
    Image.open(out).crop(tuple(crop)).save(out.replace(".png", "_crop.png"))
