import sys, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
p, crop = sys.argv[1], json.loads(sys.argv[2])
which = sys.argv[3] if len(sys.argv) > 3 else "east"
lab = np.load(f'work/iso{p}_lab.npy'); meta = json.load(open(f'work/iso{p}.json'))
img = Image.open(f'pages/p{p}-000.png').convert('RGB')
d = ImageDraw.Draw(img)
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
x0, y0, x1, y1 = crop
for i in meta["keep"]:
    ys, xs = np.nonzero(lab == i)
    inb = (xs > x0) & (xs < x1) & (ys > y0) & (ys < y1)
    if not inb.any(): continue
    xs, ys = xs[inb], ys[inb]
    for k in ([np.argmax(xs)] if which == "east" else [np.argmin(xs)] if which == "west" else [np.argmax(xs), np.argmin(xs)]):
        d.text((xs[k] - 30, ys[k] - 26), str(i), fill=(220, 0, 0), font=f)
    col = tuple(int(c) for c in np.random.default_rng(i).integers(0, 200, 3))
    for x, y in zip(xs[::3], ys[::3]): d.point((x, y), fill=col)
img.crop(crop).save(f'work/e{p}.png')
