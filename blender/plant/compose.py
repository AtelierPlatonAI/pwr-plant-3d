"""Raw frames -> final frames: vignette, scrims, texts (title, captions, circuit labels, HUD, fission schematic, end card), dither, encode.

Text is never rendered in 3D. Font: assets/fonts/Inter-Medium.ttf. Decimal comma, no-break space before units.

Usage:
  python3 blender/plant/compose.py --frames 100,200 --out out/video/comp      PNG composites (2160 x 2700) for inspection
  python3 blender/plant/compose.py --encode                                   all frames -> master and 1080 x 1350 mp4 (libx264)
  python3 blender/plant/compose.py --stills                                   poster and thumbnail
Reads out/video/raw/raw_<frame>.png and out/video/plan.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

VID = os.path.join(ROOT, "out", "video")
RAW = os.path.join(VID, "raw")
FONT = os.path.join(ROOT, "assets", "fonts", "Inter-Medium.ttf")
FONT_B = os.path.join(ROOT, "assets", "fonts", "Inter-SemiBold.ttf")
NB = " "
W, H = 2160, 2700
K = W / 1080.0   # layout values below are written for a 1080 px wide frame

INK = (236, 240, 246)
GREY = (150, 160, 174)
LIGHT = (214, 220, 228)
WARM = (255, 138, 61)

PLAN = json.load(open(os.path.join(VID, "plan.json")))
FR = PLAN["frames"]
META = PLAN["meta"]
PALETTE = json.load(open(os.path.join(ROOT, "data", "palette.json")))["plant"]
STOPS = PALETTE["temperature_stops_c"]


@lru_cache(maxsize=32)
def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, int(round(size * K)))


def fr_num(x, nd=1):
    return f"{x:.{nd}f}"


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def temp_rgb(t_c):
    """Heat cascade color (sRGB, linear blend between the palette stops: enough for a 14 px dot)."""
    ts = [s[0] for s in STOPS]
    cs = [hex_rgb(s[1]) for s in STOPS]
    t = min(max(t_c, ts[0]), ts[-1])
    for i in range(len(ts) - 1):
        if t <= ts[i + 1]:
            w = (t - ts[i]) / (ts[i + 1] - ts[i])
            return tuple(int(cs[i][k] * (1 - w) + cs[i + 1][k] * w) for k in range(3))
    return cs[-1]


def smooth_alpha(t, t0, t1, fade=0.4):
    if t <= t0 or t >= t1:
        return 0.0
    a = min((t - t0) / fade, (t1 - t) / fade, 1.0)
    return a * a * (3 - 2 * a)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def wrap(text, f, max_w):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if f.getlength(trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def put_text(img, text, xy, f, fill, alpha=1.0, anchor="la", shadow=0.6, spacing=1.25):
    """Anti-aliased text with a soft dark halo for legibility on any background. xy in frame pixels."""
    if alpha <= 0.004:
        return
    lines = text.split("\n")
    lh = int(f.size * spacing)
    wmax = max(int(f.getlength(l)) for l in lines)
    pad = int(36 * K)
    tw, th = wmax + 2 * pad, lh * len(lines) + 2 * pad
    ox = {"l": 0, "m": -wmax // 2, "r": -wmax}[anchor[0]]
    x0, y0 = int(xy[0] + ox - pad), int(xy[1] - pad)
    tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    for i, l in enumerate(lines):
        lx = pad + {"l": 0, "m": (wmax - int(f.getlength(l))) // 2, "r": wmax - int(f.getlength(l))}[anchor[0]]
        d.text((lx, pad + i * lh), l, font=f, fill=(*fill, 255))
    if shadow > 0:
        sh = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        ds = ImageDraw.Draw(sh)
        for i, l in enumerate(lines):
            lx = pad + {"l": 0, "m": (wmax - int(f.getlength(l))) // 2, "r": wmax - int(f.getlength(l))}[anchor[0]]
            ds.text((lx, pad + i * lh + int(2 * K)), l, font=f, fill=(2, 4, 8, 255))
        sh = sh.filter(ImageFilter.GaussianBlur(7 * K))
        a = np.asarray(sh)[..., 3].astype(np.float32) * shadow * 1.6
        sh_a = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        shade = Image.new("RGBA", (tw, th), (2, 4, 8, 255))
        shade.putalpha(sh_a.point(lambda v: int(v * alpha)))
        img.paste(shade, (x0, y0), shade)
    ta = tile.getchannel("A").point(lambda v: int(v * alpha))
    tile.putalpha(ta)
    img.paste(tile, (x0, y0), tile)


def text_size(text, f, spacing=1.25):
    lines = text.split("\n")
    return max(int(f.getlength(l)) for l in lines), int(f.size * spacing) * len(lines)


def vignette(a):
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h * 0.47) / (h / 2)) ** 2)
    a *= (1 - 0.28 * np.clip(d - 0.55, 0, 1) ** 1.6)[..., None]
    return a


def draw_label(img, text, anchor, alpha):
    """Circuit label beside a unit: a short thin line from below the unit, then the text. Never drawn on the unit."""
    ax, ay, rad = anchor
    f = font(30, True)
    d = ImageDraw.Draw(img, "RGBA")
    col = (214, 220, 228, int(190 * alpha))
    y0 = ay + min(rad, 400 * K) * 0.0 + 22 * K
    d.line([(ax, y0), (ax, y0 + 60 * K)], fill=col, width=max(2, int(1.6 * K)))
    put_text(img, text, (ax, y0 + 70 * K), f, INK, alpha, anchor="ma")


def draw_hud(img, rec, alpha):
    h = rec["hud"]
    if h is None or alpha <= 0.004:
        return
    x0 = 75 * K
    y = 1350 * K - 205 * K
    put_text(img, h["circuit"], (x0, y), font(22, True), LIGHT, alpha, shadow=0.5)
    place = h["place"]
    put_text(img, place[:1].upper() + place[1:], (x0, y + 31 * K), font(19), GREY, alpha, shadow=0.5)
    row_y = y + 66 * K
    put_text(img, f"t = {fr_num(h['sim'], h['dec'])}{NB}s", (x0, row_y), font(26), INK, alpha, shadow=0.5)
    p = h["p"]
    ptxt = f"{p:.0f}" if p >= 100 else (fr_num(p, 1) if p >= 1 else fr_num(p, 3))
    xt = x0 + 225 * K
    r = 7 * K
    ImageDraw.Draw(img, "RGBA").ellipse((xt - r - 12 * K, row_y + 16 * K - r, xt + r - 12 * K, row_y + 16 * K + r), fill=(*temp_rgb(h["temp"]), int(255 * alpha)))
    put_text(img, f"{h['temp']:.0f}{NB}°C", (xt + 4 * K, row_y), font(26), INK, alpha, shadow=0.5)
    put_text(img, f"{ptxt}{NB}bar", (x0 + 430 * K, row_y), font(26), INK, alpha, shadow=0.5)
    if h.get("clock"):
        kind, n = h["clock"]
        put_text(img, f"{kind} ×{n}", (x0, row_y + 44 * K), font(21, True), (255, 208, 138), alpha, shadow=0.5)


# ---------------------------------------------------------------------------
# Fission schematic (2D, supersampled, glow by blur)
# ---------------------------------------------------------------------------
def draw_fission(img, u, alpha):
    if alpha <= 0.004:
        return
    px0, py0, px1, py1 = 100 * K, 790 * K, 980 * K, 1235 * K
    S = 2
    pw, ph = int(px1 - px0), int(py1 - py0)
    layer = Image.new("RGBA", (pw * S, ph * S), (0, 0, 0, 0))
    glow = Image.new("RGBA", (pw * S, ph * S), (0, 0, 0, 0))
    d, g = ImageDraw.Draw(layer), ImageDraw.Draw(glow)
    d.rounded_rectangle((0, 0, pw * S - 1, ph * S - 1), radius=26 * K * S, fill=(5, 8, 12, 215))
    cx, cy = pw * S * 0.5, ph * S * 0.50
    u = min(max(u, 0.0), 1.0)
    a_split = 0.34
    ang = math.radians(-24)
    ux, uy = math.cos(ang), math.sin(ang)

    def disc(draw, x, y, r, col, a=255):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(*col, a))

    # lattice of the pellet: faint dots, warmed where the fragments passed
    sp = 38 * K * S
    frag_d = 0.0 if u < a_split else 215 * K * S * (1 - math.exp(-(u - a_split) / 0.20))
    heat = 0.0 if u < a_split else min((u - a_split) / 0.5, 1.0)
    nx, ny = int(pw * S / sp) + 1, int(ph * S / sp) + 1
    for i in range(nx):
        for j in range(ny):
            x, y = (i + 0.5) * sp, (j + 0.5) * sp
            w = 0.0
            if frag_d > 0:
                rx, ry = x - cx, y - cy
                along = rx * ux + ry * uy
                perp = abs(-rx * uy + ry * ux)
                if abs(along) <= frag_d + 20 * K * S:
                    w = math.exp(-(perp / (34 * K * S)) ** 2) * heat
            col = tuple(int(c0 * (1 - w) + c1 * w) for c0, c1 in zip((70, 82, 100), WARM))
            disc(d, x, y, 3.2 * K * S + 3.0 * K * S * w, col, int(110 + 140 * w))
            if w > 0.2:
                disc(g, x, y, 9 * K * S, WARM, int(120 * w))
    nuc_r = 46 * K * S
    if u < a_split:
        # neutron comes from the left and hits the nucleus
        x_n = (cx - 330 * K * S) + (330 * K * S - nuc_r - 16 * K * S) * (u / a_split) ** 1.1
        disc(d, cx, cy, nuc_r, (205, 222, 245))
        for k in range(7):
            a = k * 2 * math.pi / 7
            disc(d, cx + math.cos(a) * nuc_r * 0.5, cy + math.sin(a) * nuc_r * 0.5, nuc_r * 0.34, (150, 175, 215))
        disc(d, x_n, cy, 12 * K * S, (255, 255, 255))
        disc(g, x_n, cy, 24 * K * S, (170, 205, 255), 150)
    else:
        w = (u - a_split)
        flash = max(0.0, 1.0 - w / 0.07)
        if flash > 0:
            disc(g, cx, cy, 90 * K * S * flash + 20 * K * S, (255, 240, 220), int(220 * flash))
        for sgn in (1, -1):
            fx, fy = cx + sgn * ux * frag_d, cy + sgn * uy * frag_d
            hot = (255, int(190 - 80 * heat), int(120 - 70 * heat))
            # short wake
            for k in range(1, 7):
                kk = k / 7.0
                disc(g, fx - sgn * ux * kk * 46 * K * S, fy - sgn * uy * kk * 46 * K * S, (22 - 12 * kk) * K * S, WARM, int(70 * (1 - kk)))
            disc(d, fx, fy, 30 * K * S, hot)
            disc(g, fx, fy, (40 + 38 * heat) * K * S, WARM, int(150 + 80 * heat))
    glow = glow.filter(ImageFilter.GaussianBlur(14 * K * S))
    layer = Image.alpha_composite(layer, glow)
    # label strip
    dd = ImageDraw.Draw(layer)
    f_small = font(18)
    for txt, x, y, col in (("neutron", cx - 330 * K * S, cy + 48 * K * S, GREY), ("noyau d'uranium 235", cx, cy - 86 * K * S, GREY)):
        if u < a_split + 0.05 or "noyau" not in txt:
            pass
    layer = layer.resize((pw, ph), Image.LANCZOS)
    if alpha < 1.0:
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(layer, (int(px0), int(py0)), layer)
    # texts on top at final resolution
    put_text(img, "schematic, not to scale", (px0 + pw / 2, py1 - 52 * K), font(21), GREY, alpha, anchor="ma", shadow=0.3)
    if u < a_split + 0.1:
        put_text(img, "neutron", (px0 + pw * 0.5 - 330 * K, py0 + ph * 0.5 + 34 * K), font(22), GREY, alpha, anchor="la", shadow=0.3)
        put_text(img, "noyau d'uranium 235", (px0 + pw * 0.5, py0 + ph * 0.5 - 92 * K), font(22), GREY, alpha, anchor="ma", shadow=0.3)
    else:
        put_text(img, "the fragments heat the pellet", (px0 + pw * 0.5, py0 + ph * 0.5 - 130 * K), font(22), (255, 208, 160), alpha, anchor="ma", shadow=0.3)


# ---------------------------------------------------------------------------
# Frame
# ---------------------------------------------------------------------------
CAPS = META["captions"]
LABS = META["labels"]
END_T0 = META["end_t0"]


def compose_frame(f, raw_dir=RAW):
    rec = FR[f]
    t = rec["t"]
    im = Image.open(os.path.join(raw_dir, f"raw_{f:04d}.png")).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)   # probe renders are smaller
    a = np.asarray(im).astype(np.float32) / 255.0
    a = vignette(a)
    h = a.shape[0]
    # soft scrim behind the text zone when a caption, a label or the end card is on screen
    top_alpha = 0.0
    for key, _tx, t0, t1, _sz in CAPS:
        top_alpha = max(top_alpha, smooth_alpha(t, t0, t1))
    top_alpha = max(top_alpha, smooth_alpha(t, END_T0 - 0.2, 1e9))
    if top_alpha > 0:
        ramp = np.clip(1.0 - np.arange(h, dtype=np.float32) / (0.30 * h), 0, 1) ** 1.35
        a *= (1.0 - 0.62 * top_alpha * ramp)[:, None, None]
    bot_alpha = max(smooth_alpha(t, 8.0, 100.0, fade=0.8), 0.0)
    hud_a = smooth_alpha(t, 28.0, 93.5, fade=0.5) if rec["hud"] else 0.0
    if hud_a > 0 or smooth_alpha(t, END_T0 - 0.2, 1e9) > 0:
        rampb = np.clip((np.arange(h, dtype=np.float32) - 0.70 * h) / (0.30 * h), 0, 1) ** 1.2
        a *= (1.0 - 0.66 * max(hud_a, smooth_alpha(t, END_T0 - 0.2, 1e9)) * rampb)[:, None, None]
    rng = np.random.default_rng(f)
    a = a * 255.0 + rng.random(a.shape[:2], dtype=np.float32)[..., None] - 0.5
    im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
    # title, subtitle, captions
    for key, text, t0, t1, size in CAPS:
        al = smooth_alpha(t, t0, t1)
        if al <= 0:
            continue
        f_ = font(size, key == "title")
        if key in ("title", "subtitle"):
            lines = wrap(text, f_, 940 * K)
            put_text(im, "\n".join(lines), (540 * K, 110 * K if key == "title" else 118 * K), f_, INK, al, anchor="ma", spacing=1.22)
        else:
            lines = wrap(text, f_, 930 * K)
            put_text(im, "\n".join(lines), (75 * K, 105 * K), f_, INK, al, anchor="la", spacing=1.25)
    # circuit labels of the reveal
    for lab in LABS:
        al = smooth_alpha(t, lab["t0"], lab["t1"], fade=0.4)
        if al > 0 and lab["key"] in rec["anchors"]:
            draw_label(im, lab["text"], rec["anchors"][lab["key"]], al)
    # fission schematic
    if rec["fission"] >= -0.2:
        al = smooth_alpha(t, META["fission"][0] - 0.2, META["fission"][1] + 0.2, fade=0.35)
        draw_fission(im, rec["fission"], al)
    # end card
    ea = smooth_alpha(t, END_T0, 1e9, fade=0.6)
    if ea > 0:
        f1 = font(30)
        put_text(im, "\n".join(wrap(META["end"][0], f1, 700 * K)), (75 * K, 105 * K), f1, INK, ea, anchor="la", spacing=1.3)
        y2 = 105 * K + (len(wrap(META["end"][0], f1, 700 * K)) * f1.size * 1.3) + 26 * K
        put_text(im, META["end"][1], (75 * K, y2), font(34, True), (255, 214, 150), ea, anchor="la")
        put_text(im, "\n".join(wrap(META["honesty"], font(18), 930 * K)), (75 * K, 1350 * K - 70 * K), font(18), GREY, ea, anchor="la", spacing=1.3)
    draw_hud(im, rec, hud_a)
    return im


def _worker(f):
    return np.asarray(compose_frame(f)).tobytes()


def encode(frames, workers):
    n = len(frames)
    os.makedirs(VID, exist_ok=True)
    master = os.path.join(VID, "plant-master-2160x2700.mp4")
    small = os.path.join(VID, "plant-1080x1350.mp4")
    common = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
              "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", "-an", "-r", "30"]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", "30", "-i", "-",
           "-filter_complex",
           "[0:v]split[a][b];[a]scale=out_range=tv:out_color_matrix=bt709:flags=lanczos,format=yuv420p[m];"
           "[b]scale=1080:1350:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p[s]",
           "-map", "[m]"] + common + [master, "-map", "[s]"] + common + [small]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pending = deque()
        done = 0
        for f in frames:
            if proc.poll() is not None:
                raise RuntimeError("ffmpeg exited early")
            pending.append(ex.submit(_worker, f))
            if len(pending) >= workers * 2:
                proc.stdin.write(pending.popleft().result())
                done += 1
                if done % 100 == 0:
                    print(f"[compose] {done}/{n}", flush=True)
        while pending:
            proc.stdin.write(pending.popleft().result())
            done += 1
    proc.stdin.close()
    rc = proc.wait()
    print("[compose] ffmpeg exit", rc, master, small)
    return rc


def make_stills():
    """plant-poster-1200x628.jpg (landscape render + title) and plant-thumbnail-1080x1350.jpg (a frame of the film)."""
    raw = Image.open(os.path.join(VID, "poster_raw.png")).convert("RGB")
    a = vignette(np.asarray(raw).astype(np.float32) / 255.0)
    # left scrim so the subtitle stays readable over the lit turbine hall
    u = np.linspace(0.0, 1.0, a.shape[1], dtype=np.float32)
    s = np.clip((0.62 - u) / 0.62, 0.0, 1.0)
    a = a * (1.0 - 0.6 * s * s * (3.0 - 2.0 * s))[None, :, None]
    im = Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
    pw, ph = im.size
    kk = pw / 1200.0
    ft, fs = ImageFont.truetype(FONT_B, int(round(40 * kk))), ImageFont.truetype(FONT, int(round(18 * kk)))
    title = META["captions"][0][1]
    sub = META["captions"][1][1]
    lines = wrap(title, ft, 600 * kk)
    global K
    old_k = K
    K = kk  # put_text pads with K
    put_text(im, "\n".join(lines), (60 * kk, 80 * kk), ft, INK, 1.0, anchor="la", spacing=1.2)
    y2 = 80 * kk + len(lines) * ft.size * 1.2 + 24 * kk
    put_text(im, "\n".join(wrap(sub, fs, 640 * kk)), (60 * kk, y2), fs, GREY, 1.0, anchor="la", spacing=1.35)
    K = old_k
    im.resize((1200, 628), Image.LANCZOS).save(os.path.join(VID, "plant-poster-1200x628.jpg"), quality=93, subsampling=0)
    f = int(round(float(os.environ.get("THUMB_T", 13.6)) * 30))
    c = compose_frame(f)
    c.resize((1080, 1350), Image.LANCZOS).save(os.path.join(VID, "plant-thumbnail-1080x1350.jpg"), quality=93, subsampling=0)
    print("wrote poster and thumbnail (thumbnail frame", f, ")")


def key_stills(raw_dir):
    """Composed key stills (1080x1350, lanczos from the 2160x2700 render) in out/video/stills/NAME.png."""
    out = os.path.join(VID, "stills")
    os.makedirs(out, exist_ok=True)
    only = [x for x in os.environ.get("KEY_ONLY", "").split(",") if x]
    for name, t in META["key_stills"].items():
        if only and name not in only:
            continue
        f = int(round(t * 30))
        im = compose_frame(f, raw_dir)
        im.resize((1080, 1350), Image.LANCZOS).save(os.path.join(out, f"{name}.png"))
        print("wrote", name, "frame", f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="")
    ap.add_argument("--out", default=os.path.join(VID, "comp"))
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--key-stills", action="store_true")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    if args.key_stills:
        key_stills(os.path.join(VID, "stills_raw"))
        return
    if args.stills:
        make_stills()
        return
    if args.encode:
        sys.exit(encode(list(range(META["n"])), args.workers))
    os.makedirs(args.out, exist_ok=True)
    for f in [int(x) for x in args.frames.split(",") if x]:
        im = compose_frame(f, args.raw)
        p = os.path.join(args.out, f"comp_{f:04d}.png")
        im.save(p)
        im.resize((W // 2, H // 2), Image.LANCZOS).save(os.path.join(args.out, f"comp_{f:04d}_1080.png"))
        print("wrote", p)


if __name__ == "__main__":
    main()
