"""Turn the extracted isohyets of one HMR-51 figure into a lon/lat grid of PMP depths."""
import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from refine import poly_terms
from georef import to_px

def inverse(inv, x, y):
    P = poly_terms(x, y, inv["deg"])
    return P @ np.array(inv["cl"]), P @ np.array(inv["ca"])

def forward(inv, g, lon, lat, it=6):
    x, y = to_px(g, lon, lat)
    x, y = np.asarray(x, float), np.asarray(y, float)
    for _ in range(it):
        l0, a0 = inverse(inv, x, y)
        l1, a1 = inverse(inv, x + 1, y)
        l2, a2 = inverse(inv, x, y + 1)
        J = np.stack([np.stack([l1 - l0, l2 - l0], -1), np.stack([a1 - a0, a2 - a0], -1)], -2)  # d(lon,lat)/d(x,y)
        r = np.stack([lon - l0, lat - a0], -1)
        d = np.linalg.solve(J, r[..., None])[..., 0]
        x, y = x + d[..., 0], y + d[..., 1]
    return x, y

def stipple_mask(im, box):
    x0, y0, x1, y1 = box
    lab, n = ndi.label(im)
    sizes = ndi.sum(im, lab, range(1, n + 1))
    sl = ndi.find_objects(lab)
    dots = np.zeros(im.shape, float)
    for i, s in enumerate(sl, 1):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if 8 <= sizes[i - 1] <= 60 and h <= 9 and w <= 9:
            cy, cx = (s[0].start + s[0].stop) // 2, (s[1].start + s[1].stop) // 2
            if x0 < cx < x1 and y0 < cy < y1:
                dots[cy, cx] = 1
    dens = ndi.uniform_filter(dots, 41) * 41 * 41  # dots per 41x41 px window
    m = dens >= 4
    m = ndi.binary_closing(m, np.ones((25, 25)))
    m = ndi.binary_opening(m, np.ones((15, 15)))
    return m

def build(page, gfile, invfile, labfile, values, out, box, lon_rng=(-105, -66), lat_rng=(24.5, 49.5), step=0.25):
    im = np.array(Image.open(page).convert('L')) < 128
    g, inv = json.load(open(gfile)), json.load(open(invfile))
    lab = np.load(labfile)
    vals = sorted(set(values.values()))
    D, F = {}, {}
    for v in vals:
        m = np.isin(lab, [int(k) for k, vv in values.items() if vv == v])
        d, idx = ndi.distance_transform_edt(~m, return_indices=True)
        D[v], F[v] = d, idx
    st = stipple_mask(im, box)
    lons = np.arange(lon_rng[0], lon_rng[1] + 1e-9, step)
    lats = np.arange(lat_rng[0], lat_rng[1] + 1e-9, step)
    LO, LA = np.meshgrid(lons, lats)
    X, Y = forward(inv, g, LO, LA)
    rows = []
    x0, y0, x1, y1 = box
    for lo, la, x, y in zip(LO.ravel(), LA.ravel(), X.ravel(), Y.ravel()):
        if not (x0 + 5 < x < x1 - 5 and y0 + 5 < y < y1 - 5):
            continue
        xi, yi = int(round(x)), int(round(y))
        ds = sorted((D[v][yi, xi], v) for v in vals)
        da, va = ds[0]
        k = vals.index(va)
        nb = [vals[j] for j in (k - 1, k + 1) if 0 <= j < len(vals)]
        db, vb = min((D[v][yi, xi], v) for v in nb)
        pa = F[va][:, yi, xi] - np.array([yi, xi]); pb = F[vb][:, yi, xi] - np.array([yi, xi])
        cosang = float(pa @ pb / (np.linalg.norm(pa) * np.linalg.norm(pb) + 1e-9))
        flag = 0
        if da < 1.5:
            v = va
        elif cosang > 0.5:  # both isohyets on the same side: beyond the last line, hold its value
            v, flag = va, 1
        else:
            v = va + (vb - va) * da / (da + db)
        rows.append((round(lo, 3), round(la, 3), round(float(v), 2), flag, int(st[yi, xi])))
    with open(out, "w") as f:
        f.write("lon,lat,pmp_in,beyond_last_isohyet,stippled\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    return rows, st

if __name__ == "__main__":
    page, gfile, invfile, labfile, valfile, out, box = sys.argv[1:8]
    rows, st = build(page, gfile, invfile, labfile, json.load(open(valfile)), out, json.loads(box))
    print(len(rows), "grid points;", sum(r[3] for r in rows), "beyond last isohyet;", sum(r[4] for r in rows), "stippled")
