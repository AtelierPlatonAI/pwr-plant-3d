"""Post-process the raw render: soft vignette, temperature legend, lanczos downscale.

Usage: python3 finish.py raw.png out_basename [--no-legend]
Writes out_basename-2160x2700.png and out_basename-1080x1350.png
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pwr.geom import P  # noqa: E402

# repo-local font first (SIL OFL, see assets/fonts/Inter-LICENSE.txt), the gas-plant-3d copy only as a fallback
FONT_CANDIDATES = [os.path.join(ROOT, "assets", "fonts", "Inter-Medium.ttf"),
                   "/home/user/Projects/gas-plant-3d/assets/fonts/Inter-Medium.ttf"]
FONT = next((f for f in FONT_CANDIDATES if os.path.exists(f)), FONT_CANDIDATES[0])
T_MIN, T_MAX = P("temperature_range_c")

raw_path, out_base = sys.argv[1], sys.argv[2]
cmap = json.load(open(os.path.join(os.path.dirname(raw_path), "colormap.json")))

im = Image.open(raw_path).convert("RGB")
W, H = im.size
k = W / 2160  # scale factor for layout values written at 2160 px wide

# Soft radial vignette
a = np.asarray(im).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W]
d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H * 0.47) / (H / 2)) ** 2)
a *= (1 - 0.28 * np.clip(d - 0.55, 0, 1) ** 1.6)[..., None]
im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))

draw = ImageDraw.Draw(im)
if "--no-legend" in sys.argv:
    im.save(f"{out_base}-{W}x{H}.png")
    im.resize((W // 2, H // 2), Image.LANCZOS).save(f"{out_base}-{W // 2}x{H // 2}.png")
    print("wrote", f"{out_base}-{W}x{H}.png", f"{out_base}-{W // 2}x{H // 2}.png")
    sys.exit(0)

# Temperature legend, bottom left
x0, y0 = int(150 * k), int(H - 230 * k)
bw, bh = int(560 * k), int(16 * k)
bar = Image.new("RGB", (bw, bh))
for x in range(bw):
    c = cmap[int(x / (bw - 1) * 255)]
    for y in range(bh):
        bar.putpixel((x, y), tuple(int(v * 255 + 0.5) for v in c))
mask = Image.new("L", (bw, bh), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw - 1, bh - 1), radius=bh // 2, fill=255)
im.paste(bar, (x0, y0), mask)

f_lab = ImageFont.truetype(FONT, int(38 * k))
f_cap = ImageFont.truetype(FONT, int(34 * k))
grey, light = (138, 148, 162), (214, 220, 228)
draw.text((x0, y0 - int(70 * k)), "Température de l'eau", font=f_cap, fill=grey)
draw.text((x0, y0 + bh + int(22 * k)), f"{T_MIN:g} °C", font=f_lab, fill=light)
draw.text((x0 + bw, y0 + bh + int(22 * k)), f"{T_MAX:g} °C", font=f_lab, fill=light, anchor="ra")

im.save(f"{out_base}-{W}x{H}.png")
im.resize((W // 2, H // 2), Image.LANCZOS).save(f"{out_base}-{W // 2}x{H // 2}.png")
print("wrote", f"{out_base}-{W}x{H}.png", f"{out_base}-{W // 2}x{H // 2}.png")
