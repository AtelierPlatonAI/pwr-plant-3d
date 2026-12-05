"""Film v4 review package (spec, last section).

    python3 review_v4.py list keys        frames of the keystills (comma separated)
    python3 review_v4.py list prev        frames of the motion previews
    python3 review_v4.py stills RAW_DIR [F1,F2,..]   compose the keystills (COMPOSE_W=1080) to out/video/review_v4/keystills/ and the contact sheets
    python3 review_v4.py previews RAW_DIR compose the previews (COMPOSE_W=540) to out/video/review_v4/preview_*.mp4 (overlay included)
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "out", "video", "review_v4")
FPS = 30
N = 4794

# (name, start s, end s, step s) of the keystills; (name, start, end) of the previews
KEYS = [("a", 13, 42, 1.0), ("b", 45, 56, 1.0), ("c", 64, 72, 1.0), ("d", 104, 118, 1.0), ("sep", 70, 78, 0.5), ("chain", 53, 84, 1.0), ("tower", 119, 124, 1.0)]
PREV = [("p_0_42", 0, 42), ("p_45_56", 45, 56), ("p_64_72", 64, 72), ("p_104_118", 104, 118), ("p_70_78", 70, 78), ("p_53_84", 53, 84), ("p_119_124", 119, 124)]


def key_frames():
    out = {}
    for name, a, b, st in KEYS:
        t = float(a)
        while t <= b + 1e-6:
            f = min(int(round(t * FPS)), N - 1)
            out.setdefault(f, []).append(name)
            t += st
    return out


def prev_frames():
    s = set()
    for _n, a, b in PREV:
        s |= set(range(int(a * FPS), min(int(b * FPS), N)))
    return sorted(s)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def sheets(group, frames, imgs, cols=6, tw=270, th=338):
    per = cols * 4
    for k in range(0, len(frames), per):
        part = frames[k:k + per]
        rows = (len(part) + cols - 1) // cols
        sh = Image.new("RGB", (cols * tw, rows * th), (10, 10, 12))
        for i, f in enumerate(part):
            im = imgs[f].resize((tw, th), Image.LANCZOS)
            ImageDraw.Draw(im).text((6, 6), f"{f / FPS:.1f} s", fill=(255, 230, 120), font=font(16))
            sh.paste(im, ((i % cols) * tw, (i // cols) * th))
        p = os.path.join(OUT, "sheets", f"{group}_{k // per + 1:02d}.png")
        sh.save(p)
        print("wrote", p, flush=True)


def stills(raw, only=None):
    """only: set of frames to recompose; the other keystills are read back from the files of the previous run (fix rounds)."""
    import compose as C
    os.makedirs(os.path.join(OUT, "keystills"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "sheets"), exist_ok=True)
    kf = key_frames()
    imgs = {}
    for f in sorted(kf):
        p = os.path.join(OUT, "keystills", f"t{f / FPS:06.2f}_f{f:04d}.png")
        if only is not None and f not in only and os.path.exists(p):
            imgs[f] = Image.open(p).convert("RGB")
            continue
        im = C.compose_frame(f, raw)
        im = im.resize((1080, 1350), Image.LANCZOS)
        imgs[f] = im
        im.save(p)
    for name, a, b, st in KEYS:
        fr = sorted({f for f, g in kf.items() if name in g})
        sheets(name, fr, imgs)


def previews(raw):
    import compose as C
    os.makedirs(OUT, exist_ok=True)
    for name, a, b in PREV:
        out = os.path.join(OUT, f"{name}.mp4")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{C.W}x{C.H}", "-framerate", "30", "-i", "-",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in range(int(a * FPS), min(int(b * FPS), N)):
            proc.stdin.write(np.asarray(C.compose_frame(f, raw)).tobytes())
        proc.stdin.close()
        print("preview", out, "exit", proc.wait(), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        if sys.argv[2] == "keys":
            print(",".join(str(f) for f in sorted(key_frames())))
        else:
            print(",".join(str(f) for f in prev_frames()))
    elif cmd == "stills":
        stills(sys.argv[2], {int(x) for x in sys.argv[3].split(",")} if len(sys.argv) > 3 else None)
    elif cmd == "previews":
        previews(sys.argv[2])
