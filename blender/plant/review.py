"""Review package of film v2 (spec round 2, section 5): lists of frames to render, motion strips, key still contact sheets, low-res preview.

    python3 review.py list strips        frames of every motion strip (comma separated, for animate.py --frames)
    python3 review.py list keys          frames of the key stills (one every 2 s)
    COMPOSE_W=1080 python3 review.py strips      compose and tile the motion strips   -> out/video/review/strips/*.png
    python3 review.py keysheets                  contact sheets of out/video/stills   -> out/video/review/keysheets/*.png
    COMPOSE_W=540 python3 review.py preview      low-res mp4 of the whole film        -> out/video/review/preview-540x675.mp4

Render commands (GPU power limit 280 W checked first) are in render_video.sh (modes review_strips, review_keys, review_preview).
"""
import json
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "out", "video")
REV = os.path.join(VID, "review")
STRIP_RAW = os.path.join(REV, "strips_raw")
PREV_RAW = os.path.join(REV, "preview_raw")
PLAN = json.load(open(os.path.join(VID, "plan.json")))
FPS = PLAN["meta"]["fps"]
N = PLAN["meta"]["n"]
STEP, COUNT = 4, 8                      # a strip: 8 frames, one every 4 frames (about 1 s)


def shot(name):
    return next(s for s in PLAN["meta"]["shots"] if s["name"] == name)


def fidx(t):
    return min(max(int(round(t * FPS)), 0), N - 1)


def moments():
    """name -> list of 8 frame numbers. CFD (6 phases each), 1D (start, middle, end), relays (3 each), every camera transition."""
    out = {}

    def add(name, t0):
        f0 = min(max(fidx(t0), 0), N - 1 - STEP * (COUNT - 1))
        out[name] = [f0 + STEP * i for i in range(COUNT)]

    for zone, shot_name in (("vessel", "cfd_vessel"), ("tower", "cfd_tower")):
        s = shot(shot_name)
        d = s["t1"] - s["t0"]
        for k, ph in enumerate((0.0, 0.8, 2.0, 3.2, 4.6, 6.4)):          # ghost, wall mesh, planes, colour front, streamlines, fade out (of 8 s)
            add(f"cfd_{zone}_{k}", s["t0"] + min(ph / 8.0 * d, d - 1.1))
    for nm, shot_name in (("fuel1d", "fuel1d"), ("hp1d", "hp")):
        s = shot(shot_name)
        d = s["t1"] - s["t0"]
        for k, a in enumerate((0.0, 0.4, 0.8)):
            add(f"{nm}_{k}", s["t0"] + a * (d - 1.1))
    for r in ("relay1", "relay2"):
        s = shot(r)
        d = s["t1"] - s["t0"]
        for k, a in enumerate((0.0, 0.5, 1.0)):
            add(f"{r}_{k}", s["t0"] + a * (d - 1.1))
    runs, cur = [], None
    for i, rec in enumerate(PLAN["frames"]):
        on = bool(rec.get("alt")) and rec.get("xfade", 0.0) > 0.0
        if on and cur is None:
            cur = i
        if not on and cur is not None:
            runs.append(cur)
            cur = None
    for k, f in enumerate(runs):
        shot_to = PLAN["frames"][f + 2]["shot"]
        add(f"transition_{k + 1:02d}_{shot_to}", (f - 8) / FPS)
    return out


def preview_frames():
    return list(range(N))


def key_frames():
    return {n: fidx(t) for n, t in PLAN["meta"]["key_stills"].items()}


# ---------------------------------------------------------------------------
def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def tile(images, cols, tw, th, labels, pad=8):
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad + 26) + pad), (14, 16, 20))
    d = ImageDraw.Draw(sheet)
    f = _font(18)
    for i, (im, lb) in enumerate(zip(images, labels)):
        x, y = pad + (i % cols) * (tw + pad), pad + (i // cols) * (th + pad + 26)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, y + 26))
        d.text((x + 4, y + 2), lb, fill=(210, 216, 224), font=f)
    return sheet


def make_strips():
    import compose as C
    os.makedirs(os.path.join(REV, "strips"), exist_ok=True)
    for name, frames in moments().items():
        ims, labels = [], []
        for f in frames:
            ims.append(C.compose_frame(f, STRIP_RAW))
            labels.append(f"{name}  f{f}  {f / FPS:.2f} s")
        tw = 540
        th = tw * 5 // 4
        sheet = tile(ims, 4, tw, th, labels)
        sheet.save(os.path.join(REV, "strips", f"{name}.png"))
        print("wrote", name, flush=True)


def make_keysheets(per_sheet=8):
    os.makedirs(os.path.join(REV, "keysheets"), exist_ok=True)
    names = list(PLAN["meta"]["key_stills"])
    for k in range(0, len(names), per_sheet):
        grp = names[k:k + per_sheet]
        ims = [Image.open(os.path.join(VID, "stills", f"{n}.png")).convert("RGB") for n in grp]
        sheet = tile(ims, 4, 432, 540, [f"{n}  {PLAN['meta']['key_stills'][n]:.0f} s" for n in grp])
        p = os.path.join(REV, "keysheets", f"keys_{k // per_sheet + 1:02d}.png")
        sheet.save(p)
        print("wrote", p, flush=True)


def _prev_worker(f):
    import compose as C
    return np.asarray(C.compose_frame(f, PREV_RAW)).tobytes()


def make_preview(workers=10):
    import compose as C
    os.makedirs(REV, exist_ok=True)
    out = os.path.join(REV, f"preview-{C.W}x{C.H}.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{C.W}x{C.H}", "-framerate", "30", "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pending = deque()
        for i, f in enumerate(preview_frames()):
            pending.append(ex.submit(_prev_worker, f))
            if len(pending) >= workers * 2:
                proc.stdin.write(pending.popleft().result())
            if i % 300 == 0:
                print("[preview]", i, flush=True)
        while pending:
            proc.stdin.write(pending.popleft().result())
    proc.stdin.close()
    rc = proc.wait()
    print("preview", out, "exit", rc)
    return rc


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        what = sys.argv[2]
        if what == "strips":
            print(",".join(str(f) for f in sorted({f for fr in moments().values() for f in fr})))
        elif what == "keys":
            print(",".join(str(f) for f in key_frames().values()))
        elif what == "moments":
            print(json.dumps(moments(), indent=1))
    elif cmd == "strips":
        make_strips()
    elif cmd == "keysheets":
        make_keysheets()
    elif cmd == "preview":
        sys.exit(make_preview())
