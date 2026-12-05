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
W = int(os.environ.get("COMPOSE_W", 2160))
H = W * 5 // 4
K = W / 1080.0   # layout values below are written for a 1080 px wide frame

INK = (236, 240, 246)
GREY = (150, 160, 174)
LIGHT = (214, 220, 228)
WARM = (255, 138, 61)

PLAN = json.load(open(os.environ.get("PLAN_JSON") or os.path.join(VID, "plan.json")))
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
    for txt, x, y, col in (("neutron", cx - 330 * K * S, cy + 48 * K * S, GREY), ("uranium-235 nucleus", cx, cy - 86 * K * S, GREY)):
        if u < a_split + 0.05 or "noyau" not in txt:
            pass
    layer = layer.resize((pw, ph), Image.LANCZOS)
    if alpha < 1.0:
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(layer, (int(px0), int(py0)), layer)
    # texts on top at final resolution
    put_text(img, "schematic, not to scale", (px0 + pw / 2, py1 - 60 * K), font(30), GREY, alpha, anchor="ma", shadow=0.3)
    if u < a_split + 0.1:
        put_text(img, "neutron", (px0 + pw * 0.5 - 330 * K, py0 + ph * 0.5 + 34 * K), font(30), GREY, alpha, anchor="la", shadow=0.3)
        put_text(img, "uranium-235 nucleus", (px0 + pw * 0.5, py0 + ph * 0.5 - 100 * K), font(30), GREY, alpha, anchor="ma", shadow=0.3)
    else:
        put_text(img, "the fragments heat the pellet", (px0 + pw * 0.5, py0 + ph * 0.5 - 140 * K), font(30), (255, 208, 160), alpha, anchor="ma", shadow=0.3)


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
            ax_ = rec["anchors"][lab["key"]]
            draw_label(im, lab["text"], [ax_[0] * W / 2160.0, ax_[1] * W / 2160.0, ax_[2] * W / 2160.0], al)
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


# ---------------------------------------------------------------------------
# v2 test images: raw render + sidecar JSON (captions, labels, strip, profile curve ...) -> composed 2160x2700 and 1080x1350
# ---------------------------------------------------------------------------
TESTS_DIR = os.path.join(VID, "v2_tests")
CYAN = (91, 192, 200)


def draw_tag(img, text, xy, alpha=1.0, accent=(214, 220, 228), size=21):
    """Small technical label: a short accent bar then the text (used for '3D simulation', '1D physical model')."""
    if alpha <= 0.004:
        return
    d = ImageDraw.Draw(img, "RGBA")
    x, y = xy
    f = font(size, True)
    w, h = text_size(text, f)
    d.rounded_rectangle((x, y + 4 * K, x + 5 * K, y + h - 8 * K), radius=2 * K, fill=(*accent, int(255 * alpha)))
    put_text(img, text, (x + 18 * K, y), f, LIGHT, alpha, shadow=0.5)


def hatch_rect(d, box, color, step=9, width=1.4, alpha=150):
    x0, y0, x1, y1 = box
    k = step * K
    x = x0 - (y1 - y0)
    while x < x1:
        ax, ay, bx, by = x, y1, x + (y1 - y0), y0
        # clip the diagonal to the box
        if ax < x0:
            ay -= (x0 - ax)
            ax = x0
        if bx > x1:
            by += (bx - x1)
            bx = x1
        if ax < bx:
            d.line([(ax, ay), (bx, by)], fill=(*color, alpha), width=max(2, int(width * K)))
        x += k


def draw_strip_old(img, st, alpha=1.0):
    """1D strip (spec section 7): the current circuit as a horizontal line split into the model cells, colored by the computed
    temperature, a dot for the hero, 'Model 1D' at the left, hatched and labelled where the 3D CFD takes over.
    st: dict(cells=[temp_c ...], hero=u in [0,1], cfd=[[u0,u1], ...], name='1D model')."""
    if alpha <= 0.004:
        return
    x0, x1 = 215 * K, 1005 * K
    y = 1350 * K - 292 * K
    h = 11 * K
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    n = len(st["cells"])
    cw = (x1 - x0) / n
    gap = max(1.5 * K, 1.0)
    for i, t in enumerate(st["cells"]):
        c = temp_rgb(t)
        d.rectangle((x0 + i * cw + gap / 2, y, x0 + (i + 1) * cw - gap / 2, y + h), fill=(*c, 235))
    for u0, u1 in st.get("cfd", []):
        a, b = x0 + u0 * (x1 - x0), x0 + u1 * (x1 - x0)
        d.rectangle((a, y - 3 * K, b, y + h + 3 * K), fill=(8, 11, 16, 255))
        hatch_rect(d, (a, y - 3 * K, b, y + h + 3 * K), (170, 182, 198), step=7, alpha=210)
        d.rectangle((a, y - 3 * K, b, y + h + 3 * K), outline=(170, 182, 198, 200), width=max(2, int(1.3 * K)))
    hx = x0 + st["hero"] * (x1 - x0)
    r = 8.5 * K
    d.ellipse((hx - r - 4 * K, y + h / 2 - r - 4 * K, hx + r + 4 * K, y + h / 2 + r + 4 * K), fill=(6, 9, 13, 255))
    d.ellipse((hx - r, y + h / 2 - r, hx + r, y + h / 2 + r), fill=(255, 247, 235, 255), outline=(255, 247, 235, 255))
    if alpha < 1.0:
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(layer, (0, 0), layer)
    put_text(img, st.get("name", "1D model"), (75 * K, y - 8 * K), font(20, True), LIGHT, alpha, shadow=0.8)
    for u0, u1 in st.get("cfd", []):
        put_text(img, "3D CFD", (x0 + (u0 + u1) / 2 * (x1 - x0), y - 34 * K), font(17, True), (214, 220, 228), alpha, anchor="ma", shadow=0.8)


TEST_ORDER = ["a_subchannel", "b_relay1", "c_wide2", "d_fuel1d", "e_hp1d", "f_vessel_mesh", "f_vessel_field", "g_tower_mesh", "g_tower_field",
              "h_follow_strip"]
TEST_TITLES = {
    "a_subchannel": "a  Subchannel: crowd and heat waves",
    "b_relay1": "b  Relay 1: waves cross the tube wall",
    "c_wide2": "c  Wide shot 2 (secondary lit)",
    "d_fuel1d": "d  1D moment: fuel rod",
    "e_hp1d": "e  1D moment: HP turbine",
    "f_vessel_mesh": "f1  Vessel CFD: mesh half drawn",
    "f_vessel_field": "f2  Vessel CFD: field, streamlines",
    "g_tower_mesh": "g1  Tower CFD: mesh half drawn",
    "g_tower_field": "g2  Tower CFD: field, streamlines",
    "h_follow_strip": "h  Follow with the 1D strip",
}


def contact_sheet(cols=5, tw=432, th=540):
    """out/video/v2_tests/contact.png: all test images with their names."""
    n = len(TEST_ORDER)
    rows = (n + cols - 1) // cols
    lab_h = 52
    pad = 18
    W_ = cols * (tw + pad) + pad
    H_ = rows * (th + lab_h + pad) + pad
    sheet = Image.new("RGB", (W_, H_), (10, 13, 18))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 19)
    for i, nm in enumerate(TEST_ORDER):
        r, c = divmod(i, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + lab_h + pad)
        im = Image.open(os.path.join(TESTS_DIR, f"{nm}.png")).convert("RGB").resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (x, y))
        d.text((x, y + th + 12), TEST_TITLES.get(nm, nm), font=f, fill=(214, 220, 228))
    sheet.save(os.path.join(TESTS_DIR, "contact.png"))
    print("wrote contact.png", sheet.size)


def compose_test(name, raw=None):
    side = json.load(open(os.path.join(TESTS_DIR, "raw", f"{name}.json")))
    im = Image.open(raw or os.path.join(TESTS_DIR, "raw", f"{name}.png")).convert("RGB")
    a = vignette(np.asarray(im).astype(np.float32) / 255.0)
    h = a.shape[0]
    if side.get("caption"):
        ramp_ = np.clip(1.0 - np.arange(h, dtype=np.float32) / (0.30 * h), 0, 1) ** 1.35
        a *= (1.0 - 0.62 * ramp_)[:, None, None]
    if side.get("hud") or side.get("strip"):
        rampb = np.clip((np.arange(h, dtype=np.float32) - 0.70 * h) / (0.30 * h), 0, 1) ** 1.2
        a *= (1.0 - 0.66 * rampb)[:, None, None]
    rng = np.random.default_rng(1)
    a = a * 255.0 + rng.random(a.shape[:2], dtype=np.float32)[..., None] - 0.5
    img = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
    for fn in side.get("draw", []):          # extra 2D layers registered below
        DRAWERS[fn["kind"]](img, fn)
    if side.get("caption"):
        f_ = font(side.get("caption_size", 40))
        put_text(img, "\n".join(wrap(side["caption"], f_, 930 * K)), (75 * K, 105 * K), f_, INK, 1.0, anchor="la", spacing=1.25)
    if side.get("tag"):
        draw_tag(img, side["tag"], (75 * K, side.get("tag_y", 1350 - 300) * K))
    if side.get("strip"):
        draw_strip_old(img, side["strip"])
    if side.get("hud"):
        h_ = side["hud"]
        draw_hud(img, dict(hud=h_), 1.0)
    os.makedirs(TESTS_DIR, exist_ok=True)
    img.save(os.path.join(TESTS_DIR, f"{name}_2160.png"))
    img.resize((1080, 1350), Image.LANCZOS).save(os.path.join(TESTS_DIR, f"{name}.png"))
    print("wrote", name)


DRAWERS = {}


def aa_paste(img, bbox, draw_fn, S=3):
    """Draw into a supersampled RGBA tile (draw_fn(draw, scale, origin)) and paste it down with Lanczos: crisp anti-aliased thin shapes."""
    x0, y0, x1, y1 = [int(v) for v in bbox]
    tile = Image.new("RGBA", ((x1 - x0) * S, (y1 - y0) * S), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(tile), S, (x0, y0))
    tile = tile.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    img.paste(tile, (x0, y0), tile)


def draw_marker(img, o):
    """'You are here': a ring with a second ring expanding and fading out (pulse), and the label to its right."""
    x, y = o["x"], o["y"]
    r = o.get("r", 34) * K
    ph = o.get("phase", 0.35)
    col = o.get("color", (255, 247, 235))
    pad = int(r * 3.4)

    def fn(d, S, org):
        cx, cy = (x - org[0]) * S, (y - org[1]) * S
        w = max(2.0, 2.4 * K) * S
        d.ellipse((cx - r * S, cy - r * S, cx + r * S, cy + r * S), outline=(*col, 255), width=int(w))
        r2 = r * (1.0 + 1.6 * ph) * S
        a = int(230 * (1 - ph) ** 1.5)
        d.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=(*col, a), width=int(w * (1 - 0.4 * ph)))
        d.ellipse((cx - 5 * K * S, cy - 5 * K * S, cx + 5 * K * S, cy + 5 * K * S), fill=(*col, 255))
    aa_paste(img, (x - pad, y - pad, x + pad, y + pad), fn)
    if o.get("text"):
        put_text(img, o["text"], (x, y - r * 3.1 - 28 * K), font(24, True), INK, 1.0, anchor="ma", shadow=0.7)


def draw_legend(img, o):
    """Three circuit swatches with their names, the active one at full strength, the others at 40 %."""
    x, y = o.get("x", 75) * K, o.get("y", 1130) * K
    for i, (key, name, rgb) in enumerate(o["items"]):
        a = 1.0 if key == o["active"] else 0.4
        yy = y + i * 46 * K
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle((x, yy + 9 * K, x + 44 * K, yy + 15 * K), radius=3 * K, fill=(*rgb, int(255 * a)))
        put_text(img, name, (x + 62 * K, yy - 4 * K), font(25, key == o["active"]), INK if key == o["active"] else GREY, a, shadow=0.5)


FUEL_RAMP = [(339.0, "#F2B134"), (540.0, "#FF6A2B"), (900.0, "#FF9C45"), (1253.0, "#FFE3A6")]


def fuel_rgb(t_c):
    ts = [t for t, _ in FUEL_RAMP]
    cs = [hex_rgb(c) for _, c in FUEL_RAMP]
    t = min(max(t_c, ts[0]), ts[-1])
    for i in range(len(ts) - 1):
        if t <= ts[i + 1]:
            w = (t - ts[i]) / (ts[i + 1] - ts[i])
            return tuple(int(cs[i][k] * (1 - w) + cs[i + 1][k] * w) for k in range(3))
    return cs[-1]


def draw_profile(img, o):
    """Temperature profile of the rod (1D model): T against the radius, colored like the rings, node dots, the gap and the cladding marked."""
    x0, y0, x1, y1 = [v * K for v in o["box"]]
    pad_l, pad_b, pad_t, pad_r = 78 * K, 62 * K, 54 * K, 40 * K
    px0, px1, py0, py1 = x0 + pad_l, x1 - pad_r, y0 + pad_t, y1 - pad_b
    rmax, tmin, tmax = o["r_clad_o"], 60.0, 1330.0
    X = lambda r: px0 + (r / rmax) * (px1 - px0)
    Y = lambda t: py1 - (t - tmin) / (tmax - tmin) * (py1 - py0)
    n = int(math.floor(o["n_shown"]))
    r, T = o["r"], o["T"]

    def fn(d, S, org):
        ox, oy = org
        P = lambda x, y: ((x - ox) * S, (y - oy) * S)
        d.rounded_rectangle((P(x0, y0)[0], P(x0, y0)[1], P(x1, y1)[0], P(x1, y1)[1]), radius=22 * K * S, fill=(5, 8, 12, 205))
        # frame: horizontal guide lines and ticks
        for tv in (400, 800, 1200):
            d.line([P(px0, Y(tv)), P(px1, Y(tv))], fill=(120, 132, 148, 70), width=max(1, int(1.2 * K * S)))
        for rv in (0, 1, 2, 3, 4):
            d.line([P(X(rv), py1), P(X(rv), py1 + 9 * K)], fill=(150, 160, 174, 190), width=max(1, int(1.6 * K * S)))
        d.line([P(px0, py1), P(px1, py1)], fill=(150, 160, 174, 190), width=max(1, int(1.6 * K * S)))
        # cladding band
        d.rectangle((*P(X(o["r_clad_i"]), py0), *P(X(o["r_clad_o"]), py1)), fill=(242, 177, 52, 38))
        d.rectangle((*P(X(o["r_pel"]), py0), *P(X(o["r_clad_i"]), py1)), fill=(0, 0, 0, 0))
        # curve, colored per segment, with node dots
        w = max(2, int(3.4 * K * S))
        for i in range(1, min(n, len(r))):
            a, b = (X(r[i - 1]), Y(T[i - 1])), (X(r[i]), Y(T[i]))
            if abs(r[i] - r[i - 1]) > 0.0006 * 1:      # the helium gap: the jump is drawn dashed, the model has no node inside
                for k in range(0, 8, 2):
                    p0 = (a[0] + (b[0] - a[0]) * k / 8, a[1] + (b[1] - a[1]) * k / 8)
                    p1 = (a[0] + (b[0] - a[0]) * (k + 1) / 8, a[1] + (b[1] - a[1]) * (k + 1) / 8)
                    d.line([P(*p0), P(*p1)], fill=(*fuel_rgb(T[i]), 150), width=int(w * 0.7))
                continue
            d.line([P(*a), P(*b)], fill=(*fuel_rgb(0.5 * (T[i] + T[i - 1])), 255), width=w)
        for i in range(min(n, len(r))):
            rr = 2.7 * K * S
            cx, cy = P(X(r[i]), Y(T[i]))
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(*fuel_rgb(T[i]), 255))
    aa_paste(img, (x0, y0, x1, y1), fn)
    f = font(19)
    put_text(img, "Temperature (°C)", (x0 + 26 * K, y0 + 14 * K), font(18, True), LIGHT, 1.0, shadow=0.3)
    for tv in (400, 800, 1200):
        put_text(img, f"{tv:,}", (px0 - 14 * K, Y(tv) - 14 * K), font(16), GREY, 1.0, anchor="ra", shadow=0.3)
    for rv in (0, 1, 2, 3, 4):
        put_text(img, f"{rv}", (X(rv), py1 + 14 * K), font(16), GREY, 1.0, anchor="ma", shadow=0.3)
    put_text(img, "radius from the rod axis (mm)", (px1, py1 + 34 * K), font(16), GREY, 1.0, anchor="ra", shadow=0.3)
    if n >= 1:
        put_text(img, f"{T[0]:,.0f}{NB}°C at the centre", (X(r[0]) + 230 * K, Y(T[0]) - 46 * K), font(22, True), (255, 214, 150), 1.0, shadow=0.5)
    if n >= len(r):
        put_text(img, f"{T[-1]:,.0f}{NB}°C at the rod surface", (px1 - 8 * K, Y(T[-1]) + 14 * K), font(22, True), (255, 214, 150), 1.0, anchor="ra", shadow=0.5)
        put_text(img, "helium gap", (X(0.5 * (o["r_pel"] + o["r_clad_i"])) - 10 * K, py0 + 8 * K), font(16), GREY, 1.0, anchor="ra", shadow=0.3)
        put_text(img, "cladding", (X(0.5 * (o["r_clad_i"] + o["r_clad_o"])) + 6 * K, py0 + 8 * K), font(16), (242, 190, 90), 1.0, anchor="la", shadow=0.3)


def draw_stages(img, o):
    """Pressure and temperature at the inlet of each HP stage, above its box (the 1D model values), with a short leader line."""
    d = ImageDraw.Draw(img, "RGBA")
    fs, fm = font(16), font(19, True)
    y_lab = min(l["y"] for l in o["labels"]) - 150 * K
    xs_ = [l["x"] for l in o["labels"]]
    plate = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(plate).rounded_rectangle((min(xs_) - 60 * K, y_lab - 26 * K, max(xs_) + 60 * K, y_lab + 84 * K), radius=20 * K, fill=(4, 7, 11, 170))
    plate = plate.filter(ImageFilter.GaussianBlur(5 * K))
    img.paste(plate, (0, 0), plate)
    for l in o["labels"]:
        a = l["on"]
        if a <= 0.004:
            continue
        x = l["x"]
        d.line([(x, y_lab + 78 * K), (x, l["y"] - 6 * K)], fill=(214, 220, 228, int(150 * a)), width=max(2, int(1.5 * K)))
        put_text(img, f"{l['i']}", (x, y_lab - 2 * K), font(17, True), GREY, a, anchor="ma", shadow=0.4)
        put_text(img, f"{l['p']:.0f}{NB}bar", (x, y_lab + 18 * K), fm, INK, a, anchor="ma", shadow=0.6)
        put_text(img, f"{l['t']:.0f}{NB}°C", (x, y_lab + 45 * K), fs, (255, 214, 150), a, anchor="ma", shadow=0.6)


def draw_field_legend(img, o):
    """Small color bar of the computed field (bottom right above the tag line): title, low and high values."""
    x0, x1, y = 640 * K, 1005 * K, (1350 - 168) * K
    h = 12 * K
    n = 80
    bar = Image.new("RGBA", (int(x1 - x0), int(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(bar)
    for i in range(n):
        u = i / (n - 1)
        if o.get("stops"):
            from_stops = o["stops"]
            uu = u ** o.get("gamma", 1.0)
            col = None
            for (u0, c0), (u1, c1) in zip(from_stops, from_stops[1:]):
                if uu <= u1:
                    w = (uu - u0) / (u1 - u0)
                    a_, b_ = hex_rgb(c0), hex_rgb(c1)
                    col = tuple(int(a_[k] * (1 - w) + b_[k] * w) for k in range(3))
                    break
            col = col or hex_rgb(from_stops[-1][1])
        else:
            col = temp_rgb(15.0 + u * 215.0)
        d.rectangle((i * bar.width / n, 0, (i + 1) * bar.width / n + 1, h), fill=(*col, 255))
    img.paste(bar, (int(x0), int(y)), bar)
    put_text(img, o["title"], (x0, y - 36 * K), font(19, True), LIGHT, 1.0, shadow=0.6)
    put_text(img, o["lo"], (x0, y + 18 * K), font(17), GREY, 1.0, shadow=0.6)
    put_text(img, o["hi"], (x1, y + 18 * K), font(17), GREY, 1.0, anchor="ra", shadow=0.6)


DRAWERS["field_legend"] = draw_field_legend
DRAWERS["stages"] = draw_stages
DRAWERS["profile"] = draw_profile
DRAWERS["marker"] = draw_marker
DRAWERS["legend"] = draw_legend


# ---------------------------------------------------------------------------
# Film v2 overlays (all texts at least 30 px at 1080, except the HUD clock)
# ---------------------------------------------------------------------------
import importlib.util as _ilu  # noqa: E402

sys.path.insert(0, HERE)
from tracks import load_tracks  # noqa: E402

TRK = load_tracks()
SENSOR_H = 36.0  # camera sensor height (mm), as in video_plan.py


def project(pos, tgt, lens, shift, p):
    """World point -> normalized frame coords in [-1, 1] (same camera model as video_plan.project)."""
    pos, tgt = np.asarray(pos, float), np.asarray(tgt, float)
    f = tgt - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= max(np.linalg.norm(r), 1e-12)
    u = np.cross(r, f)
    d = np.asarray(p, float) - pos
    dep = float(d @ f)
    if dep <= 0.0005:
        return None
    tv = (SENSOR_H / 2.0) / lens
    return float(d @ r) / dep / (tv * 0.8), float(d @ u) / dep / tv - 2 * shift, dep

FIELD_STOPS = ["#1E4E5C", "#2A9D8F", "#E9C46A", "#F4A261", "#F08A4B", "#FFF1D6"]
PELLET_RAMP = [(1253.0, "#FFF6D8"), (1030.0, "#FFD27A"), (800.0, "#F4A261"), (640.0, "#E0602A"), (538.0, "#8A2A12")]
STRIPS = META.get("strips", {})
CIRC_RGB = {"primary": (240, 138, 75), "secondary": (233, 196, 106), "cooling": (91, 192, 200)}
CIRC_NAME = {"primary": "Primary circuit", "secondary": "Secondary circuit", "cooling": "Cooling circuit"}


def fuel_rgb(t_c):
    ts = [p_[0] for p_ in PELLET_RAMP][::-1]
    cs = [hex_rgb(p_[1]) for p_ in PELLET_RAMP][::-1]
    t = min(max(t_c, ts[0]), ts[-1])
    for i in range(len(ts) - 1):
        if t <= ts[i + 1]:
            w = (t - ts[i]) / (ts[i + 1] - ts[i])
            return tuple(int(cs[i][k] * (1 - w) + cs[i + 1][k] * w) for k in range(3))
    return cs[-1]


def field_rgb(u):
    u = min(max(u, 0.0), 1.0) * (len(FIELD_STOPS) - 1)
    i = min(int(u), len(FIELD_STOPS) - 2)
    w = u - i
    a_, b_ = hex_rgb(FIELD_STOPS[i]), hex_rgb(FIELD_STOPS[i + 1])
    return tuple(int(a_[k] * (1 - w) + b_[k] * w) for k in range(3))


LABEL_LOG = []        # (text, contrast ratio of the label text over what is behind it), filled by draw_leader when LABEL_CHECK is set
TEXT_LUM = 0.88       # relative luminance of the INK colour of the labels


def _rel_lum(rgb):
    """Relative luminance (WCAG) of an array of sRGB pixels, 0..255."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def adaptive_alpha(img, box, alpha, target=0.0125):
    """Backing opacity for a label: at least `alpha`, raised when the pixels behind the text are bright so that the 85th percentile of their luminance,
    once darkened by the plate, stays under `target` (about 7:1 contrast for white text)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.size[0]), min(y1, img.size[1])
    if x1 <= x0 or y1 <= y0:
        return alpha
    lum = float(np.percentile(_rel_lum(np.asarray(img.crop((x0, y0, x1, y1)).convert("RGB"))), 85))
    if lum <= 1e-6:
        return alpha
    return float(min(max(alpha, 1.0 - target / lum), 0.94))


def backing(img, box, alpha=0.5, blur=6, radius=18):
    """Soft dark backing plate for overlay texts."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(box, radius=radius * K, fill=(4, 7, 11, int(255 * alpha)))
    layer = layer.filter(ImageFilter.GaussianBlur(blur * K))
    img.paste(layer, (0, 0), layer)


def draw_hud(img, rec, alpha):
    h = rec["hud"]
    if h is None or alpha <= 0.004:
        return
    x0 = 75 * K
    y = (1350 - 222) * K
    # soft dark backing under the whole block, darker where the background is bright (same rule as the leader labels, same look as the strip plate)
    box = (x0 - 30 * K, y - 14 * K, x0 + 650 * K, y + (84 + (46 + 34 if h.get("clock") else 44)) * K)
    backing(img, box, adaptive_alpha(img, box, 0.45) * alpha)
    if os.environ.get("LABEL_CHECK") and alpha > 0.95:
        crop = np.asarray(img.crop((int(x0), int(y), int(x0 + 620 * K), int(y + 120 * K))).convert("RGB"))
        LABEL_LOG.append(("HUD block (grey line)", (float(_rel_lum(np.array(GREY, float))) + 0.05) / (float(np.percentile(_rel_lum(crop), 85)) + 0.05)))
    put_text(img, h["circuit"], (x0, y), font(30, True), LIGHT, alpha, shadow=0.6)
    place = h["place"]
    put_text(img, place[:1].upper() + place[1:], (x0, y + 40 * K), font(30), GREY, alpha, shadow=0.6)
    row_y = y + 84 * K
    put_text(img, f"t = {fr_num(h['sim'], h['dec'])}{NB}s", (x0, row_y), font(30), INK, alpha, shadow=0.6)
    xt = x0 + 235 * K
    r = 8 * K
    ImageDraw.Draw(img, "RGBA").ellipse((xt - r - 14 * K, row_y + 21 * K - r, xt + r - 14 * K, row_y + 21 * K + r), fill=(*temp_rgb(h["temp"]), int(255 * alpha)))
    put_text(img, f"{h['temp']:.0f}{NB}°C", (xt + 6 * K, row_y), font(30), INK, alpha, shadow=0.6)
    p = h["p"]
    ptxt = f"{p:.0f}" if p >= 100 else (fr_num(p, 1) if p >= 1 else fr_num(p, 3))
    put_text(img, f"{ptxt}{NB}bar", (x0 + 470 * K, row_y), font(30), INK, alpha, shadow=0.6)
    if h.get("clock"):
        kind, n = h["clock"]
        put_text(img, f"{kind} ×{n}", (x0, row_y + 46 * K), font(22, True), (255, 208, 138), alpha, shadow=0.6)


def draw_strip2(img, rec, alpha):
    """1D strip above the HUD on a soft dark backing: the circuit as a line of cells coloured by the computed temperature, a dot for the hero,
    hatched where the 3D CFD covers the circuit. Labels at least 30 px."""
    st = rec.get("strip")
    if not st or alpha <= 0.004:
        return
    S = STRIPS[st["hero"]]
    x0, x1 = 75 * K, 1005 * K
    y = (1350 - 318) * K
    h = 24 * K
    backing(img, (40 * K, y - 92 * K, 1040 * K, y + 40 * K), 0.55 * alpha)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    cells = S["cells"]
    n = len(cells)
    cw = (x1 - x0) / n
    gap = max(1.5 * K, 1.0)
    # cells have equal width inside a segment: reuse the segment widths
    xs = []
    for sg in S["segs"]:
        a, b = x0 + sg["u0"] * (x1 - x0), x0 + sg["u1"] * (x1 - x0)
        for k in range(sg["n"]):
            xs.append((a + (b - a) * k / sg["n"], a + (b - a) * (k + 1) / sg["n"]))
    for (a, b), t in zip(xs, cells):
        d.rectangle((a + gap / 2, y, b - gap / 2, y + h), fill=(*temp_rgb(t), 240))
    for u0, u1 in S["cfd"]:
        a, b = x0 + u0 * (x1 - x0), x0 + u1 * (x1 - x0)
        d.rectangle((a, y - 3 * K, b, y + h + 3 * K), fill=(8, 11, 16, 255))
        hatch_rect(d, (a, y - 3 * K, b, y + h + 3 * K), (176, 190, 206), step=7, alpha=215)
        d.rectangle((a, y - 3 * K, b, y + h + 3 * K), outline=(176, 190, 206, 210), width=max(2, int(1.4 * K)))
    hx = x0 + st["u"] * (x1 - x0)
    r = 13 * K
    d.ellipse((hx - r - 5 * K, y + h / 2 - r - 5 * K, hx + r + 5 * K, y + h / 2 + r + 5 * K), fill=(6, 9, 13, 255))
    d.ellipse((hx - r, y + h / 2 - r, hx + r, y + h / 2 + r), fill=(255, 247, 235, 255))
    if alpha < 1.0:
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(layer, (0, 0), layer)
    # each label is centred above ITS segment; the one that holds the dot is bright, the other at 45 %
    cuts = [(0.0, 0.0)] + [tuple(h) for h in S["cfd"]] + [(1.0, 1.0)]
    ones = [(cuts[i][1], cuts[i + 1][0]) for i in range(len(cuts) - 1) if cuts[i + 1][0] - cuts[i][1] > 1e-6]
    f_ = font(30, True)
    for (u0, u1), text in [(h, "3D CFD") for h in S["cfd"]] + [(o, "1D model") for o in ones]:
        cx = x0 + (u0 + u1) / 2 * (x1 - x0)
        tw_ = text_size(text, f_)[0]
        cx = min(max(cx, x0 + tw_ / 2), x1 - tw_ / 2)
        here = u0 - 1e-6 <= st["u"] <= u1 + 1e-6
        put_text(img, text, (cx, y - 62 * K), f_, LIGHT, alpha * (1.0 if here else 0.45), anchor="ma", shadow=0.8)


def draw_marker2(img, rec, alpha):
    """'We are here': ring with a pulse, label offset by a thin leader line (never on the loop)."""
    mk = rec.get("marker")
    if not mk or alpha <= 0.004:
        return
    x, y = mk[0] * W / 2160.0, mk[1] * W / 2160.0
    r = 34 * K
    ph = (rec["t"] * 0.9) % 1.0
    pad = int(r * 3.4)

    def fn(d, S, org):
        cx, cy = (x - org[0]) * S, (y - org[1]) * S
        w = max(2.0, 2.4 * K) * S
        col = (255, 247, 235)
        d.ellipse((cx - r * S, cy - r * S, cx + r * S, cy + r * S), outline=(*col, int(255 * alpha)), width=int(w))
        r2 = r * (1.0 + 1.6 * ph) * S
        d.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=(*col, int(230 * (1 - ph) ** 1.5 * alpha)), width=int(w * (1 - 0.4 * ph)))
        d.ellipse((cx - 5 * K * S, cy - 5 * K * S, cx + 5 * K * S, cy + 5 * K * S), fill=(*col, int(255 * alpha)))
    aa_paste(img, (x - pad, y - pad, x + pad, y + pad), fn)
    right = x < W * 0.62
    ex, ey = (x + 130 * K, y - 150 * K) if right else (x - 130 * K, y - 150 * K)
    d = ImageDraw.Draw(img, "RGBA")
    ang = math.atan2(ey - y, ex - x)
    d.line([(x + math.cos(ang) * (r + 8 * K), y + math.sin(ang) * (r + 8 * K)), (ex, ey)], fill=(255, 247, 235, int(210 * alpha)), width=max(2, int(1.6 * K)))
    put_text(img, "we are here", (ex + (10 * K if right else -10 * K), ey - 18 * K), font(30, True), INK, alpha, anchor="la" if right else "ra", shadow=0.8)



def draw_side_tags(img, rec):
    """Labels of the two sides of the tube wall in the relay shots: dot of the side colour + text (30 px at 1080), fade with the shot."""
    tags = rec["fx"].get("tags")
    if not tags:
        return
    tt, dur = rec["fx"].get("tt", 0.0), rec["fx"].get("dur", 5.0)
    a = min(smooth_alpha_ss(tt / 0.6), 1.0 - smooth_alpha_ss((tt - (dur - 0.6)) / 0.6))
    if a <= 0.004:
        return
    for text, x, y, rgb in tags:
        f_ = font(30, True)
        w_ = text_size(text, f_)[0] if isinstance(text_size(text, f_), tuple) else 400 * K
        backing(img, (x * K - 16 * K, y * K - 10 * K, x * K + 44 * K + w_ + 16 * K, y * K + 50 * K), 0.55 * a)
        r = 9 * K
        ImageDraw.Draw(img, "RGBA").ellipse((x * K + 4 * K, y * K + 20 * K, x * K + 4 * K + 2 * r, y * K + 20 * K + 2 * r), fill=(*rgb, int(255 * a)))
        put_text(img, text, (x * K + 34 * K, y * K), f_, INK, a, shadow=0.7)


def draw_legend2(img, rec, alpha):
    fx = rec["fx"]
    if fx["kind"] != "loops" or alpha <= 0.004:
        return
    act = fx.get("active")
    x, y = 75 * K, (1350 - 232) * K
    for i, key in enumerate(("primary", "secondary", "cooling")):
        on = (act is None) or key == act
        a = alpha * (1.0 if on else 0.5)
        yy = y + i * 50 * K
        ImageDraw.Draw(img, "RGBA").rounded_rectangle((x, yy + 12 * K, x + 52 * K, yy + 20 * K), radius=4 * K, fill=(*CIRC_RGB[key], int(255 * a)))
        put_text(img, CIRC_NAME[key], (x + 72 * K, yy - 4 * K), font(30, key == act), INK if on else GREY, a, shadow=0.7)


LEAD_RGB = dict(CIRC_RGB)
LEAD_RGB["steam"] = (226, 232, 240)


def wrap_balanced(text, f, max_w):
    """Greedy wrap, then the narrowest width that gives the same number of lines: the lines have similar lengths and the last one is never a lone word
    ('Primary water, inside the / tube' becomes 'Primary water, / inside the tube')."""
    lines = wrap(text, f, max_w)
    n = len(lines)
    if n < 2:
        return lines
    lo, hi = max(f.getlength(w) for w in text.split(" ")), max_w
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if len(wrap(text, f, mid)) <= n:
            hi = mid
        else:
            lo = mid
    return wrap(text, f, hi + 1.0)


LEADER_SAFE = (60, 250, 1020, 930)      # text box window at 1080 px: below the caption block, above the 1D strip and the bottom HUD


def leader_geom(text, x, y, dx, dy, size=30, dot=True, wrap_w=430):
    """Layout of a leader as drawn (positions in frame pixels; x, y: dot in 2160-frame pixels, dx, dy: text offset in 1080-frame pixels): wrapped lines,
    text box, line ends. Shared by draw_leader and the R10 check (video_checks.py)."""
    f_ = font(size, True)
    lines = wrap_balanced(text, f_, wrap_w * K)
    txt = "\n".join(lines)
    tw, th = text_size(txt, f_)
    x, y = x * W / 2160.0, y * W / 2160.0
    right = dx >= 0
    ax_, ay_ = x + dx * K, y + dy * K
    lo_x, lo_y, hi_x, hi_y = [v * K for v in LEADER_SAFE]
    if right:
        ax_ = min(max(ax_, lo_x), hi_x - tw)
    else:
        ax_ = min(max(ax_, lo_x + tw), hi_x)
    ay_ = min(max(ay_, lo_y), hi_y - th)
    ex = ax_ - 14 * K if right else ax_ + 14 * K
    ey = ay_ + 20 * K
    ang = math.atan2(ey - y, ex - x)
    r0 = (9 * K + 3 * K) if dot else 40 * K
    sx, sy = x + math.cos(ang) * r0, y + math.sin(ang) * r0
    bx0, bx1 = (ax_ - 12 * K, ax_ + tw + 12 * K) if right else (ax_ - tw - 12 * K, ax_ + 12 * K)
    box = (bx0, ay_ - 8 * K, bx1, ay_ + th + 4 * K)
    return dict(lines=lines, txt=txt, font=f_, tw=tw, th=th, x=x, y=y, right=right, ax=ax_, ay=ay_, ex=ex, ey=ey, sx=sx, sy=sy, box=box, length=math.hypot(ex - sx, ey - sy) / K)


def draw_leader(img, text, x, y, dx, dy, rgb, alpha, size=30, dot=True, wrap_w=430):
    """Label of a region: a dot inside the region (circuit colour), a thin leader line and the text on a soft backing (R6). Positions in 2160-frame
    pixels for the tip and in 1080-frame pixels for the offset; the text box is kept inside the safe area of the frame."""
    if alpha <= 0.004:
        return
    g = leader_geom(text, x, y, dx, dy, size, dot, wrap_w)
    f_, txt, tw, th, x, y, right, ax_, ay_, ex, ey, sx, sy, box = [g[k] for k in ("font", "txt", "tw", "th", "x", "y", "right", "ax", "ay", "ex", "ey", "sx", "sy", "box")]
    d = ImageDraw.Draw(img, "RGBA")
    backing(img, box, adaptive_alpha(img, box, 0.5) * alpha)
    if os.environ.get("LABEL_CHECK") and alpha > 0.95:
        tx0, ty0, tx1, ty1 = (ax_, ay_, ax_ + tw, ay_ + th) if right else (ax_ - tw, ay_, ax_, ay_ + th)
        crop = np.asarray(img.crop((int(tx0), int(ty0), int(tx1), int(ty1))).convert("RGB"))
        LABEL_LOG.append((text, (TEXT_LUM + 0.05) / (float(np.percentile(_rel_lum(crop), 85)) + 0.05)))
    d.line([(sx, sy), (ex, ey)], fill=(*rgb, int(235 * alpha)), width=max(2, int(1.8 * K)))
    if dot:
        r = 9 * K
        d.ellipse((x - r - 3 * K, y - r - 3 * K, x + r + 3 * K, y + r + 3 * K), fill=(6, 9, 13, int(230 * alpha)))
        d.ellipse((x - r, y - r, x + r, y + r), fill=(*rgb, int(255 * alpha)))
    put_text(img, txt, (ax_, ay_), f_, INK, alpha, anchor="la" if right else "ra", shadow=0.7)


def draw_leaders(img, rec):
    for ld in rec.get("leaders") or []:
        draw_leader(img, ld["text"], ld["x"], ld["y"], ld["dx"], ld["dy"], LEAD_RGB[ld["col"]], ld["a"])


def draw_hero_tag(img, rec):
    """Temperature tag of the new hero of a relay: thin leader from the molecule, the value in the heat colour (rises while the heat arrives)."""
    tg = rec.get("tag")
    if not tg or tg["a"] <= 0.004:
        return
    draw_leader(img, f"{tg['T']:.0f}{NB}°C", tg["x"], tg["y"], tg["dx"], tg["dy"], temp_rgb(tg["T"]), tg["a"], dot=False, wrap_w=300)


def draw_tag2(img, rec):
    fx = rec["fx"]
    a = fx.get("tag_a", 0.0)
    if not fx.get("tag") or a <= 0.004:
        return
    x, y = 75 * K, 236 * K
    d = ImageDraw.Draw(img, "RGBA")
    f = font(30, True)
    w, hh = text_size(fx["tag"], f)
    d.rounded_rectangle((x, y + 4 * K, x + 6 * K, y + hh - 10 * K), radius=3 * K, fill=(214, 220, 228, int(255 * a)))
    put_text(img, fx["tag"], (x + 20 * K, y), f, LIGHT, a, shadow=0.7)


def draw_profile2(img, rec):
    fx = rec["fx"]
    if fx["kind"] != "fuel1d":
        return
    a = fx.get("tag_a", 0.0)
    if a <= 0.004:
        return
    f1 = json.load(open(os.path.join(ROOT, "out", "fuel1d.json")))
    prof = f1["profile_avg"]
    g = f1["geometry_m"]
    n = int(math.floor(len(prof) * smooth_alpha_ss((fx["u"] - 0.10) / 0.62)))
    x0, y0, x1, y1 = 75 * K, 884 * K, 1005 * K, 1300 * K
    pad_l, pad_b, pad_t, pad_r = 110 * K, 70 * K, 62 * K, 36 * K
    px0, px1, py0, py1 = x0 + pad_l, x1 - pad_r, y0 + pad_t, y1 - pad_b
    rmax, tmin, tmax = g["clad_outer_radius"] * 1000, 60.0, 1330.0
    X = lambda r: px0 + (r / rmax) * (px1 - px0)
    Y = lambda t: py1 - (t - tmin) / (tmax - tmin) * (py1 - py0)
    r_mm = [p_[0] * 1000 for p_ in prof]
    T = [p_[1] for p_ in prof]

    def fn(d, S, org):
        P = lambda xx, yy: ((xx - org[0]) * S, (yy - org[1]) * S)
        d.rounded_rectangle((*P(x0, y0), *P(x1, y1)), radius=22 * K * S, fill=(5, 8, 12, int(205 * a)))
        for tv in (400, 800, 1200):
            d.line([P(px0, Y(tv)), P(px1, Y(tv))], fill=(120, 132, 148, int(70 * a)), width=max(1, int(1.2 * K * S)))
        d.line([P(px0, py1), P(px1, py1)], fill=(150, 160, 174, int(190 * a)), width=max(1, int(1.6 * K * S)))
        d.rectangle((*P(X(g["clad_inner_radius"] * 1000), py0), *P(X(g["clad_outer_radius"] * 1000), py1)), fill=(154, 164, 175, int(46 * a)))
        w = max(2, int(3.6 * K * S))
        for i in range(1, min(n, len(r_mm))):
            aa_, bb_ = (X(r_mm[i - 1]), Y(T[i - 1])), (X(r_mm[i]), Y(T[i]))
            col = (*fuel_rgb(0.5 * (T[i] + T[i - 1])), int(255 * a)) if abs(r_mm[i] - r_mm[i - 1]) < 0.6 else (150, 160, 174, int(150 * a))
            if abs(r_mm[i] - r_mm[i - 1]) >= 0.0006 * 1000 * 0.5:
                for kk in range(0, 8, 2):
                    p0 = (aa_[0] + (bb_[0] - aa_[0]) * kk / 8, aa_[1] + (bb_[1] - aa_[1]) * kk / 8)
                    p1 = (aa_[0] + (bb_[0] - aa_[0]) * (kk + 1) / 8, aa_[1] + (bb_[1] - aa_[1]) * (kk + 1) / 8)
                    d.line([P(*p0), P(*p1)], fill=(*fuel_rgb(T[i]), int(150 * a)), width=int(w * 0.7))
                continue
            d.line([P(*aa_), P(*bb_)], fill=col, width=w)
        for i in range(min(n, len(r_mm))):
            rr = 3.0 * K * S
            cx, cy = P(X(r_mm[i]), Y(T[i]))
            d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(*fuel_rgb(T[i]), int(255 * a)))
    aa_paste(img, (x0, y0, x1, y1), fn)
    put_text(img, "Temperature (°C)", (x0 + 28 * K, y0 + 16 * K), font(30, True), LIGHT, a, shadow=0.3)
    for tv in (400, 800, 1200):
        put_text(img, f"{tv:,}", (px0 - 14 * K, Y(tv) - 22 * K), font(30), GREY, a, anchor="ra", shadow=0.3)
    for rv in (0, 2, 4):
        put_text(img, f"{rv}", (X(rv), py1 + 12 * K), font(30), GREY, a, anchor="ma", shadow=0.3)
    put_text(img, "radius (mm)", (px1, py1 + 12 * K), font(30), GREY, a, anchor="ra", shadow=0.3)
    if n >= 1:
        put_text(img, f"{T[0]:,.0f}{NB}°C at the centre", (X(r_mm[0]) + 230 * K, Y(T[0]) - 20 * K), font(30, True), (255, 226, 170), a, shadow=0.5)
    if n >= len(r_mm):
        put_text(img, f"{T[-1]:,.0f}{NB}°C at the rod surface", (px1 - 8 * K, Y(T[-1]) + 10 * K), font(30, True), (255, 226, 170), a, anchor="ra", shadow=0.5)


def smooth_alpha_ss(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def draw_stage_labels(img, rec):
    fx = rec["fx"]
    if fx["kind"] != "hp1d":
        return
    path = os.path.join(VID, "hp_stages.json")
    if not os.path.exists(path):
        return
    hp = json.load(open(path))
    boxes = hp["boxes"]
    sec = json.load(open(os.path.join(ROOT, "out", "secondary1d.json")))
    stages = [s_ for s_ in sec["stages"] if s_["turbine"] == "hp"]
    ms = [m for m in rec["mols"] if m["id"] == "m2"]
    xh = TRK["m2"].pos(ms[0]["sim"])[0] if ms else 73.0
    a_tag = fx.get("tag_a", 0.0)
    for i in (0, 4, 8):
        xs, ln, r_o = boxes[i]
        a = smooth_alpha_ss((xh - xs + 0.1) / 0.35) * a_tag
        if a <= 0.004:
            continue
        pr = project(rec["cam"], rec["tgt"], rec["lens"], rec["shift"], (xs + ln / 2, 0.0, hp["axis"][1] + r_o + 0.12))
        if pr is None:
            continue
        x = (pr[0] * 0.5 + 0.5) * W
        y = (0.5 - pr[1] * 0.5) * H
        s_ = stages[i]
        backing(img, (x - 100 * K, y - 128 * K, x + 100 * K, y - 18 * K), 0.6 * a, blur=4)
        d = ImageDraw.Draw(img, "RGBA")
        d.line([(x, y - 18 * K), (x, y + 6 * K)], fill=(214, 220, 228, int(200 * a)), width=max(2, int(1.8 * K)))
        put_text(img, f"{i + 1} · {s_['p_in_pa'] / 1e5:.0f}{NB}bar", (x, y - 122 * K), font(30, True), INK, a, anchor="ma", shadow=0.5)
        put_text(img, f"{s_['t_in_c']:.0f}{NB}°C", (x, y - 80 * K), font(30), (255, 214, 150), a, anchor="ma", shadow=0.5)


def draw_field_legend2(img, rec):
    lg = rec["fx"].get("legend")
    if not lg or lg["a"] <= 0.004:
        return
    a = lg["a"]
    x0, x1, y = 700 * K, 1030 * K, (1350 - 150) * K
    h = 16 * K
    bar = Image.new("RGBA", (int(x1 - x0), int(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(bar)
    n = 90
    for i in range(n):
        d.rectangle((i * bar.width / n, 0, (i + 1) * bar.width / n + 1, h), fill=(*field_rgb(i / (n - 1)), int(255 * a)))
    backing(img, (x0 - 24 * K, y - 74 * K, x1 + 24 * K, y + 76 * K), 0.5 * a)
    img.paste(bar, (int(x0), int(y)), bar)
    put_text(img, lg["title"], (x0, y - 58 * K), font(30, True), LIGHT, a, shadow=0.6)
    put_text(img, lg["lo"], (x0, y + 24 * K), font(30), GREY, a, shadow=0.6)
    put_text(img, lg["hi"], (x1, y + 24 * K), font(30), GREY, a, anchor="ra", shadow=0.6)


DIP_LO = 0.25                  # dip crossfade: the previous scene (weight wa) is gone at xf = DIP_LO, the new one (wm) is gone until xf = 1 - DIP_LO


def read_raw(f, raw_dir, alt=False):
    p = os.path.join(raw_dir, f"raw_{f:04d}{'_alt' if alt else ''}.png")
    im = Image.open(p).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    return im


def compose_frame(f, raw_dir=RAW):
    rec = FR[f]
    t = rec["t"]
    im = read_raw(f, raw_dir)
    xf = rec.get("xfade", 0.0)
    if xf > 0.004 and os.path.exists(os.path.join(raw_dir, f"raw_{f:04d}_alt.png")):
        alt_im = read_raw(f, raw_dir, True)
        if rec.get("dip"):                      # dip through black: the previous scene fades out, then the new one fades in (no double exposure)
            # v4 fix: the two weights used to be sm((xf - 0.5) * 2) and sm((0.5 - xf) * 2), both exactly 0 at xf = 0.5, so one frame was fully black (and its
            # neighbours nearly). The two ramps now overlap: the dip stays at about half brightness, never black (check_crossfades() below).
            sm = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.0), 1.0))
            wa, wm = sm((xf - DIP_LO) / (1.0 - DIP_LO)), sm((1.0 - DIP_LO - xf) / (1.0 - DIP_LO))
            im = Image.fromarray(np.clip(np.asarray(alt_im).astype(np.float32) * wa + np.asarray(im).astype(np.float32) * wm, 0, 255).astype(np.uint8))
        else:
            im = Image.blend(im, alt_im, xf)
    a = np.asarray(im).astype(np.float32) / 255.0
    a = vignette(a)
    h = a.shape[0]
    top_alpha = 0.0
    for key, _tx, t0, t1, _sz in CAPS:
        top_alpha = max(top_alpha, smooth_alpha(t, t0, t1))
    top_alpha = max(top_alpha, smooth_alpha(t, END_T0 - 0.2, 1e9), rec["fx"].get("tag_a", 0.0) * 0.7)
    if top_alpha > 0:
        ramp_ = np.clip(1.0 - np.arange(h, dtype=np.float32) / (0.30 * h), 0, 1) ** 1.35
        a *= (1.0 - 0.62 * top_alpha * ramp_)[:, None, None]
    hud_a = rec.get("hud_a", 1.0) if rec["hud"] else 0.0
    leg_a = 0.0                              # no region legend in a frame corner (R6)
    bot = max(hud_a, leg_a, smooth_alpha(t, END_T0 - 0.2, 1e9))
    if bot > 0:
        rampb = np.clip((np.arange(h, dtype=np.float32) - 0.70 * h) / (0.30 * h), 0, 1) ** 1.2
        a *= (1.0 - 0.60 * bot * rampb)[:, None, None]
    rng = np.random.default_rng(f)
    a = a * 255.0 + rng.random(a.shape[:2], dtype=np.float32)[..., None] - 0.5
    im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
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
    for lab in LABS:
        al = smooth_alpha(t, lab["t0"], lab["t1"], fade=0.4)
        if al > 0 and lab["key"] in rec["anchors"]:
            ax_ = rec["anchors"][lab["key"]]
            draw_label(im, lab["text"], [ax_[0] * W / 2160.0, ax_[1] * W / 2160.0, ax_[2] * W / 2160.0], al)
    if rec["fission"] >= -0.2:
        al = smooth_alpha(t, META["fission"][0] - 0.2, META["fission"][1] + 0.2, fade=0.35)
        draw_fission(im, rec["fission"], al)
    if rec["fx"]["kind"] == "loops" and rec.get("marker") and rec["shot"] in ("wide1", "wide2", "wide3"):
        draw_marker2(im, rec, rec["fx"].get("marker_a", rec["fx"].get("alpha", 1.0)))
    draw_leaders(im, rec)
    draw_hero_tag(im, rec)
    draw_strip2(im, rec, rec.get("hud_a", 1.0) if rec.get("strip") else 0.0)
    draw_tag2(im, rec)
    draw_profile2(im, rec)
    draw_stage_labels(im, rec)
    draw_field_legend2(im, rec)
    ea = smooth_alpha(t, END_T0, 1e9, fade=0.6)
    if ea > 0:
        f1 = font(32)
        put_text(im, "\n".join(wrap(META["end"][0], f1, 900 * K)), (75 * K, 105 * K), f1, INK, ea, anchor="la", spacing=1.3)
        y2 = 105 * K + (len(wrap(META["end"][0], f1, 900 * K)) * f1.size * 1.3) + 26 * K
        put_text(im, META["end"][1], (75 * K, y2), font(36, True), (255, 214, 150), ea, anchor="la")
        fb = font(30)
        sim_lines = wrap(META.get("simulated", ""), fb, 930 * K)
        hon_lines = wrap(META["honesty"], fb, 930 * K)
        yy = 1350 * K - 60 * K - (len(sim_lines) + len(hon_lines)) * 40 * K - 20 * K
        put_text(im, "\n".join(sim_lines), (75 * K, yy), fb, LIGHT, ea, anchor="la", spacing=1.3)
        put_text(im, "\n".join(hon_lines), (75 * K, yy + len(sim_lines) * 40 * K + 20 * K), fb, GREY, ea, anchor="la", spacing=1.3)
    draw_hud(im, rec, hud_a)
    return im



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="")
    ap.add_argument("--out", default=os.path.join(VID, "comp"))
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--key-stills", action="store_true")
    ap.add_argument("--tests", default="")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    if args.tests:
        names = TEST_ORDER if args.tests == "all" else args.tests.split(",")
        for n in names:
            compose_test(n)
        if args.tests == "all":
            contact_sheet()
        return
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
        while LABEL_LOG:
            txt_, ratio_ = LABEL_LOG.pop()
            print(f"LABEL frame {f} contrast {ratio_:.1f} : {txt_}")


if __name__ == "__main__":
    main()
