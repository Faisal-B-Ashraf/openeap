import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from PIL import Image
from georef import to_px

def thin_runs(v, maxw=4):
    out=[]; i=0
    while i < len(v):
        if v[i]:
            j=i
            while j < len(v) and v[j]: j+=1
            if j-i <= maxw: out.append((i+j-1)/2)
            i=j
        else: i+=1
    return np.array(out)

def control_points(im, g, box, tol=7):
    """Points on meridians (lon known) and parallels (lat known) near the model prediction."""
    x0, y0, x1, y1 = box
    mer, par = [], []
    for lon in range(-129, -64, 2):
        for y in range(y0 + 10, y1 - 10, 20):
            # predicted x of this meridian at row y: solve along lat
            lats = np.linspace(20, 52, 400)
            xs, ys = to_px(g, lon, lats)
            if ys.min() > y or ys.max() < y: continue
            xp = np.interp(y, ys[::-1] if ys[0] > ys[-1] else ys, xs[::-1] if ys[0] > ys[-1] else xs)
            if not (x0 + 10 < xp < x1 - 10): continue
            lo = int(xp) - tol - 3
            r = thin_runs(im[y, lo:lo + 2 * tol + 7]) + lo
            r = r[np.abs(r - xp) <= tol]
            if len(r) == 1: mer.append((lon, float(r[0]), float(y)))
    for lat in range(23, 50, 2):
        for x in range(x0 + 10, x1 - 10, 20):
            lons = np.linspace(-135, -60, 600)
            xs, ys = to_px(g, lons, lat)
            if xs.min() > x or xs.max() < x: continue
            yp = np.interp(x, xs, ys)
            if not (y0 + 10 < yp < y1 - 10): continue
            lo = int(yp) - tol - 3
            r = thin_runs(im[lo:lo + 2 * tol + 7, x]) + lo
            r = r[np.abs(r - yp) <= tol]
            if len(r) == 1: par.append((lat, float(x), float(r[0])))
    return np.array(mer), np.array(par)

def poly_terms(x, y, deg=3):
    x = (np.asarray(x) - 1700) / 1000; y = (np.asarray(y) - 1300) / 1000
    return np.stack([x**i * y**j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)

def fit_inverse(mer, par, deg=3):
    Pm = poly_terms(mer[:, 1], mer[:, 2], deg); cl, *_ = np.linalg.lstsq(Pm, mer[:, 0], rcond=None)
    Pp = poly_terms(par[:, 1], par[:, 2], deg); ca, *_ = np.linalg.lstsq(Pp, par[:, 0], rcond=None)
    rl = Pm @ cl - mer[:, 0]; ra = Pp @ ca - par[:, 0]
    return cl, ca, rl, ra

if __name__ == "__main__":
    page, gfile, box = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    im = np.array(Image.open(page).convert('L')) < 128
    g = json.load(open(gfile))
    mer, par = control_points(im, g, box)
    for it in range(3):
        cl, ca, rl, ra = fit_inverse(mer, par)
        # drop outliers > 3 sigma (wrong line picked)
        km = np.abs(rl) < max(3 * rl.std(), 0.02); ka = np.abs(ra) < max(3 * ra.std(), 0.02)
        mer, par = mer[km], par[ka]
    cl, ca, rl, ra = fit_inverse(mer, par)
    print(f"meridian pts {len(mer)}, lon resid max {np.abs(rl).max():.3f} deg rms {rl.std():.3f}")
    print(f"parallel pts {len(par)}, lat resid max {np.abs(ra).max():.3f} deg rms {ra.std():.3f}")
    json.dump({"cl": cl.tolist(), "ca": ca.tolist(), "deg": 3}, open(sys.argv[4], "w"))
