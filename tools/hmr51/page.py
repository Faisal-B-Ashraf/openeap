import sys, json, subprocess; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from PIL import Image
from refine import control_points, fit_inverse
SH = {"58": (0, 0), "63": (-7, 54), "68": (-35.5, 21.5), "73": (2.5, 78.5), "78": (80.5, 80), "83": (41.5, 26.5)}
p = sys.argv[1]
dx, dy = SH[p]
g = json.load(open('fits/g58.json'))
g["apex"] = [g["apex"][0] + dx, g["apex"][1] + dy]
box = [int(456 + dx), int(546 + dy), int(2910 + dx), int(2058 + dy)]
json.dump(g, open(f'fits/g{p}.json', 'w'))
im = np.array(Image.open(f'pages/p{p}-000.png').convert('L')) < 128
mer, par = control_points(im, g, box, tol=10)
for it in range(3):
    cl, ca, rl, ra = fit_inverse(mer, par)
    km = np.abs(rl) < max(3 * rl.std(), 0.02); ka = np.abs(ra) < max(3 * ra.std(), 0.02)
    mer, par = mer[km], par[ka]
cl, ca, rl, ra = fit_inverse(mer, par)
print(p, f"mer {len(mer)} rms {rl.std():.3f} max {np.abs(rl).max():.3f}; par {len(par)} rms {ra.std():.3f} max {np.abs(ra).max():.3f}")
json.dump({"cl": cl.tolist(), "ca": ca.tolist(), "deg": 3}, open(f'fits/inv{p}.json', 'w'))
json.dump(box, open(f'fits/box{p}.json', 'w'))
subprocess.run(["python3", "iso.py", f"pages/p{p}-000.png", f"work/iso{p}.png", json.dumps(box), "4"], check=True)
img = Image.open(f'work/iso{p}.png'); img.resize((img.width * 2 // 5, img.height * 2 // 5)).save(f'work/iso{p}_s.png')
