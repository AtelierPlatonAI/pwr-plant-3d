"""Film v4: brightness test of every crossfade frame of the film (fix round, 2026-12-05).

    python3 crossfade_check.py [RAW_DIR ...]      the first directory that holds a frame (and its _alt) is used for it

For each crossfade run of the plan (frames with xfade > 0.004) the composed picture of every frame is built the way compose.py builds it (same weights),
its mean brightness (8 bit, before the vignette and the HUD) is compared with the mean of the two scenes it blends. A frame is flagged when the composed
mean is under 40 % of the darker of the two scenes (a black dip) or when a frame is fully black. The analytical weight sum (wa + wm) is reported for
every run too, so that runs without renders are covered: it must stay at 0.5 or more.
Exit code 1 when a frame is flagged.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "out", "video")
FPS = 30


def sm(x):
    y = min(max(x, 0.0), 1.0)
    return y * y * (3 - 2 * y)


def weights(xf, dip, dip_lo):
    if dip:
        return sm((xf - dip_lo) / (1.0 - dip_lo)), sm((1.0 - dip_lo - xf) / (1.0 - dip_lo))
    return xf, 1.0 - xf


def mean8(p, size=(216, 270)):
    return float(np.asarray(Image.open(p).convert("RGB").resize(size, Image.BILINEAR), float).mean())


def main(raw_dirs):
    sys.path.insert(0, HERE)
    os.environ.setdefault("COMPOSE_W", "540")
    import compose as C
    plan = json.load(open(os.environ.get("PLAN_JSON") or os.path.join(VID, "plan.json")))["frames"]
    runs, cur = [], None
    for i, r in enumerate(plan):
        if r.get("xfade", 0.0) > 0.004:
            if cur and cur["b"] == i - 1:
                cur["b"] = i
            else:
                cur = dict(a=i, b=i, shot=r["shot"], dip=bool(r.get("dip")))
                runs.append(cur)
    bad = 0
    print("| shot | frames | dip | min weight sum | frames measured | worst composed / darker scene | flagged |")
    print("|---|---|---|---|---|---|---|")
    for run in runs:
        wsum, worst, meas, flag = 9.0, 9.0, 0, 0
        for f in range(run["a"], run["b"] + 1):
            xf = plan[f]["xfade"]
            wa, wm = weights(xf, plan[f].get("dip"), C.DIP_LO)
            wsum = min(wsum, wa + wm)
            for d in raw_dirs:
                pm, pa = os.path.join(d, f"raw_{f:04d}.png"), os.path.join(d, f"raw_{f:04d}_alt.png")
                if os.path.exists(pm) and os.path.exists(pa):
                    mm, ma = mean8(pm), mean8(pa)
                    comp = wa * ma + wm * mm
                    ratio = comp / max(min(mm, ma), 1e-6)
                    meas += 1
                    worst = min(worst, ratio)
                    if comp < 0.5 or ratio < 0.40 or (not plan[f].get("dip") and ratio < 0.8):
                        flag += 1
                    break
        if wsum < 0.5:
            flag += 1
        bad += flag
        print(f"| {run['shot']} | {run['a']} to {run['b']} | {'yes' if run['dip'] else 'no'} | {wsum:.2f} | {meas} | {'-' if meas == 0 else f'{worst:.2f}'} | {flag} |")
    print(f"\nflagged frames: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    dirs = sys.argv[1:] or [os.path.join(VID, "review_v4", "keys_raw"), os.path.join(VID, "raw")]
    sys.exit(main(dirs))
