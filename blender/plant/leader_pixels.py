"""Film v4 (fix round 2): pixel test of the leader dots.

    python3 leader_pixels.py [RAW_DIR] [--frames F1,F2,..]      (default RAW_DIR: out/video/review_v4/keys_raw, every raw frame found there)

For every frame of the plan where a leader is fully visible (alpha > 0.95) the raw 3D frame (no overlay) is read and the disc of 12 px (at 1080 x 1350)
around the dot must contain molecule pixels: red (the oxygen of the molecules, dark red to bright red) or the white of the hydrogens and of the hero.
A dot on background fails. Writes out/video/v4_leader_pixels.json and prints one line per leader and frame. Exit code 1 when a leader fails."""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "out", "video")
RAD = 12.0                 # px at 1080 wide
KEYS = ("r1_in", "r1_out", "b_liq", "b_vap", "r2_in", "r2_out")      # the labels anchored on molecules of the tube close-ups
MIN_PX = 20                # molecule pixels in the disc (an oxygen is about 50 px at this scale)


def molecule_mask(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r > 55) & (r - g > 15) & (r - b > 8)                 # also the oxygens seen through a bubble (mauve, about 103 80 93)
    white = (np.minimum(np.minimum(r, g), b) > 150) & (np.abs(r - b) < 70)
    return red | white


def main(raw_dir, frames=None):
    plan = json.load(open(os.environ.get("PLAN_JSON") or os.path.join(VID, "plan.json")))["frames"]
    rows, bad = [], 0
    if frames is None:
        frames = sorted(int(n[4:8]) for n in os.listdir(raw_dir) if n.startswith("raw_") and n.endswith(".png") and "_alt" not in n)
    for f in frames:
        lds = [l for l in plan[f].get("leaders") or [] if l["a"] > 0.95 and l["key"] in KEYS]
        if not lds:
            continue
        img = np.asarray(Image.open(os.path.join(raw_dir, f"raw_{f:04d}.png")).convert("RGB"), float)
        H, W = img.shape[:2]
        sc = W / 2160.0
        yy, xx = np.mgrid[0:H, 0:W]
        for l in lds:
            x, y = l["x"] * sc, l["y"] * sc
            d = np.hypot(xx - x, yy - y)
            disc = d <= RAD
            m = molecule_mask(img) & disc
            n = int(m.sum())
            near = None
            if n < MIN_PX:                                   # distance to the nearest molecule pixel, for the log
                mm = molecule_mask(img)
                if mm.any():
                    near = float(d[mm].min())
            ok = n >= MIN_PX
            bad += int(not ok)
            rows.append(dict(frame=f, key=l["key"], x=round(x, 1), y=round(y, 1), px=n, ok=ok, nearest=None if near is None else round(near, 1)))
            print(f"{f} {l['key']:<11} dot ({x:6.1f},{y:6.1f}) molecule px {n:4d} {'ok' if ok else 'FAIL nearest ' + str(round(near, 1) if near is not None else None)}")
    json.dump(rows, open(os.path.join(VID, "v4_leader_pixels.json"), "w"))
    print("failed:", bad, "of", len(rows))
    return 1 if bad else 0


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    fr = None
    if "--frames" in sys.argv:
        fr = [int(v) for v in sys.argv[sys.argv.index("--frames") + 1].split(",")]
        a = [x for x in a if "," not in x and not x.isdigit()]
    sys.exit(main(a[0] if a else os.path.join(VID, "review_v4", "keys_raw"), fr))
