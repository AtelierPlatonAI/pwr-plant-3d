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
    """name -> list of 8 frame numbers (v3): relay 1, relay 2, boiling, condenser, HP with shaft, fill evaporation (two shots), every shot where the crowd
    moves (one strip each), the plume seen from the street and the final shot."""
    out = {}

    def add(name, t0):
        f0 = min(max(fidx(t0), 0), N - 1 - STEP * (COUNT - 1))
        out[name] = [f0 + STEP * i for i in range(COUNT)]

    def mid(sname, a=0.5):
        s = shot(sname)
        return s["t0"] + a * max(s["t1"] - s["t0"] - STEP * (COUNT - 1) / FPS, 0.0)

    for nm in ("relay1", "relay2", "boil"):
        add(nm, mid(nm, 0.35))
    add("condenser", mid("condenser", 0.55))
    add("hp_shaft", mid("hp", 0.5))
    add("fill_film", shot("fill")["t0"] + 0.4)
    add("fill_evaporation", shot("fill2")["t0"] + 0.1)
    moving = ("prim_b1", "prim_b2", "sec_b1", "sec_b2", "sec_b3", "cool_b1", "cool_b2", "sub", "fuel1d")
    for nm in moving:
        try:
            add(f"crowd_{nm}", mid(nm, 0.5))
        except StopIteration:
            pass
    add("plume_street", shot("street")["t0"] + 0.4)
    add("final", mid("final", 0.35))
    return out


FIX_RAW = os.path.join(REV, "fix4", "raw")
FIX_OUT = os.path.join(REV, "fix4")


def fix_moments():
    """Coordinator round 4: strips (8 frames, one every 4) of the shots that changed, and one still in the middle of every leader label window."""
    strips, stills = {}, {}

    def add(name, t0):
        f0 = min(max(fidx(t0), 0), N - 1 - STEP * (COUNT - 1))
        strips[name] = [f0 + STEP * i for i in range(COUNT)]

    add("hp_shaft", shot("hp")["t0"] + 1.0)
    add("lp_cue_a", 98.6)                 # the LP cue is on from 98.5 s to 100.4 s (end of sec_b3 and start of generator)
    add("lp_cue_b", 99.6)
    add("condenser_a", shot("condenser")["t0"] + 1.4)
    add("condenser_b", shot("condenser")["t0"] + 5.4)
    add("fill_film", shot("fill")["t0"] + 0.4)
    add("fill_evaporation", shot("fill2")["t0"] + 0.1)
    for nm, f in (("hp_still", fidx(shot("hp")["t0"] + 3.0)), ("lp_still_b3", fidx(99.0)), ("lp_still_gen", fidx(100.1))):
        stills[nm] = f
    import video_plan as VP
    for ld in VP.LEADERS:
        s = shot(ld["shot"])
        stills[f"label_{ld['key']}"] = fidx(s["t0"] + 0.5 * (ld["a"] + ld["b"]))
    for w in ("relay1", "relay2"):          # first frame where the hero tag is fully visible
        s = shot(w)
        for f in range(fidx(s["t0"]), fidx(s["t1"])):
            tg = PLAN["frames"][f].get("tag")
            if tg and tg["a"] > 0.98:
                stills[f"tag_{w}"] = f
                break
    return strips, stills


def key_frames_2s():
    """One key frame every 2 s (name tNNN)."""
    return {f"t{int(2 * k):03d}": min(int(round(2.0 * k * FPS)), N - 1) for k in range(int(N / FPS / 2.0) + 1)}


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


def make_fix():
    """Compose the round 4 strips and stills (raw frames in FIX_RAW); prints the contrast of every leader label."""
    import compose as C
    os.makedirs(os.path.join(FIX_OUT, "strips"), exist_ok=True)
    os.makedirs(os.path.join(FIX_OUT, "stills"), exist_ok=True)
    strips, stills = fix_moments()
    for name, frames in strips.items():
        ims = [C.compose_frame(f, FIX_RAW) for f in frames]
        sheet = tile(ims, 4, 540, 675, [f"{name}  f{f}  {f / FPS:.2f} s" for f in frames])
        sheet.save(os.path.join(FIX_OUT, "strips", f"{name}.png"))
        print("wrote strip", name, flush=True)
    for name, f in stills.items():
        im = C.compose_frame(f, FIX_RAW).convert("RGB")
        im.save(os.path.join(FIX_OUT, "stills", f"{name}_f{f}.png"))
        while C.LABEL_LOG:
            txt, ratio = C.LABEL_LOG.pop()
            print(f"LABEL f{f} {name}: contrast {ratio:.1f} : {txt}", flush=True)
    print("done")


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


def make_keysheets2(per_sheet=12):
    """Contact sheets of the key frames every 2 s (composed 1080 frames in out/video/review/keys/)."""
    import compose as C
    kd = os.path.join(REV, "keys")
    os.makedirs(kd, exist_ok=True)
    os.makedirs(os.path.join(REV, "keysheets"), exist_ok=True)
    kf = key_frames_2s()
    raw = os.path.join(REV, "keys_raw")
    ims, names = [], []
    for nm, f in kf.items():
        im = C.compose_frame(f, raw).convert("RGB")
        im.save(os.path.join(kd, f"{nm}.png"))
        ims.append(im)
        names.append(f"{nm}  f{f}  {f / FPS:.1f} s  {PLAN['frames'][f].get('shot', '')}")
    for k in range(0, len(ims), per_sheet):
        sheet = tile(ims[k:k + per_sheet], 6, 360, 450, names[k:k + per_sheet])
        p = os.path.join(REV, "keysheets", f"keys2s_{k // per_sheet + 1:02d}.png")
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
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out]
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
        elif what == "keys2":
            print(",".join(str(f) for f in key_frames_2s().values()))
        elif what == "fix":
            st_, sl_ = fix_moments()
            print(",".join(str(f) for f in sorted({f for fr in st_.values() for f in fr} | set(sl_.values()))))
        elif what == "moments":
            print(json.dumps(moments(), indent=1))
    elif cmd == "strips":
        make_strips()
    elif cmd == "fix":
        make_fix()
    elif cmd == "keysheets":
        make_keysheets()
    elif cmd == "keysheets2":
        make_keysheets2()
    elif cmd == "preview":
        sys.exit(make_preview())
