import sys, json; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
page, out = sys.argv[1], sys.argv[2]
box = json.loads(sys.argv[3])
im = np.array(Image.open(page).convert('L')) < 128
x0, y0, x1, y1 = box
mask = np.zeros_like(im); mask[y0+4:y1-4, x0+4:x1-4] = True
dark = im & mask
k = int(sys.argv[4]) if len(sys.argv) > 4 else 4
op = ndi.binary_opening(dark, structure=np.ones((k, k)))
lab, n = ndi.label(op, structure=np.ones((3, 3)))
sl = ndi.find_objects(lab)
keep = []
for i, s in enumerate(sl, 1):
    h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
    area = (lab[s] == i).sum()
    if max(h, w) >= 60 and area >= 150:
        keep.append(i)
print("components", n, "kept", len(keep))
rgb = np.stack([~im * 255] * 3, -1).astype(np.uint8)
rgb = (rgb * 0.35 + 165).astype(np.uint8)
rng = np.random.default_rng(1)
info = {}
for i in keep:
    c = rng.integers(0, 200, 3)
    rgb[lab == i] = c
img = Image.fromarray(rgb)
d = ImageDraw.Draw(img)
try:
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
except Exception:
    f = ImageFont.load_default()
for i in keep:
    ys, xs = np.nonzero(lab == i)
    j = len(xs) // 2
    order = np.argsort(xs)
    px, py = xs[order[j]], ys[order[j]]
    d.text((px + 6, py - 40), str(i), fill=(255, 0, 0), font=f)
    info[i] = {"n": int(len(xs)), "x": [int(xs.min()), int(xs.max())], "y": [int(ys.min()), int(ys.max())]}
img.save(out)
np.save(out.replace('.png', '_lab.npy'), lab)
json.dump({"keep": keep, "info": info}, open(out.replace('.png', '.json'), 'w'))
