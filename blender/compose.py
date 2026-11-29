"""Raw frames -> final frames: vignette, text (title, unit labels, captions, HUD, legend, end card), dither, encode.

Text is never rendered in 3D. Font: assets/fonts/Inter-Medium.ttf. Decimal comma, no-break space before units.

Usage:
  python3 blender/compose.py --frames 100,200 --out out/video/comp          PNG composites (2160 x 2700) for inspection
  python3 blender/compose.py --encode                                       all frames -> master and 1080 x 1350 mp4 (libx264)
  python3 blender/compose.py --stills                                       poster and thumbnail
Reads out/video/raw/raw_<frame>.png, out/video/plan.json, out/video/colormap.json.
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
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pwr.geom import P  # noqa: E402

VID = os.path.join(ROOT, "out", "video")
RAW = os.path.join(VID, "raw")
FONT = os.path.join(ROOT, "assets", "fonts", "Inter-Medium.ttf")
NB = " "
W, H = 2160, 2700
K = W / 1080.0  # layout values below are written for a 1080 px wide frame
T_MIN, T_MAX = P("temperature_range_c")

INK = (236, 240, 246)
GREY = (150, 160, 174)
LIGHT = (214, 220, 228)

PLAN = json.load(open(os.path.join(VID, "plan.json")))
FR = PLAN["frames"]
META = PLAN["meta"]
LOOP1D = json.load(open(os.path.join(ROOT, "out", "loop1d.json")))
CMAP = json.load(open(os.path.join(VID, "colormap.json"))) if os.path.exists(os.path.join(VID, "colormap.json")) else None


@lru_cache(maxsize=32)
def font(size):
    return ImageFont.truetype(FONT, int(round(size * K)))


def fr_num(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Schedule (video seconds). Captions are sequential: never two at once, each at least 2.2 s.
# ---------------------------------------------------------------------------
TB, TD = META["birth_video_s"], META["decay_video_s"]
T_END_CARD = 46.2

N_LOOPS = 4  # the 4 loops of the plant: the end card gives the flow of the whole primary circuit
FLOW_T_S = N_LOOPS * LOOP1D["mass_flow_loop_kg_s"] / 1000.0
T_COLD = min(s["t_in_c"] for s in LOOP1D["segments"])
T_HOT = max(s["t_out_c"] for s in LOOP1D["segments"] if s["name"] in ("hot_leg", "outlet_nozzle"))

TITLE = "Le voyage d'une molécule d'eau dans un réacteur nucléaire"
SUBTITLE = "Boucle primaire d'un REP 4 boucles (centrale de Wolf Creek, données publiques NRC)"
UNIT_LABELS = [("vessel", "Cuve du réacteur", 5.6, 8.0), ("sg", "Générateur de vapeur", 8.2, 10.6), ("pump", "Pompe primaire", 10.8, 13.2)]
BIRTH = "Un neutron rapide transforme son oxygène en azote 16"
DECAY = "L'azote 16 redevient oxygène et émet un rayon gamma"
END_1 = f"Un tour de boucle{NB}: {LOOP1D['loop_time_s']:.0f}{NB}s · {T_COLD:.0f}{NB}°C →{NB}{T_HOT:.0f}{NB}°C · {FLOW_T_S:.0f}{NB}tonnes d'eau par seconde"
END_2 = "Implantation reconstituée : les plans d'implantation ne sont pas publics"

TEXTS = [  # (key, text, t0, t1, font size (1080 units), colour)
    ("title", TITLE, 0.3, 2.7, 52, INK),
    ("subtitle", SUBTITLE, 2.9, 5.5, 36, INK),
    ("birth", BIRTH, TB - 0.4, TB + 2.4, 40, INK),
    ("decay", DECAY, TD - 0.4, TD + 2.4, 40, INK),
]

# HUD place names: short segments are merged with a neighbour so that a name stays at least 1.4 s
GROUPS = [([0], "pompe primaire"), ([1, 2], "branche froide"), ([3], "descente annulaire"), ([4], "fond de cuve"), ([5], "cœur"),
          ([6], "plénum supérieur"), ([7, 8], "branche chaude"), ([9], "boîte à eau d'entrée"), ([10], "tubes en U"),
          ([11], "boîte à eau de sortie"), ([12], "branche en U")]
SEG_LABEL = {}
for idx, (segs, _lab) in enumerate(GROUPS):
    for sg in segs:
        SEG_LABEL[sg] = idx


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


def draw_legend(img, t, temp, hud_a, legend_a):
    """Temperature legend bottom left (as finish.py); in the follow it also carries the HUD (place, t, temperature)."""
    if legend_a <= 0.004:
        return
    x0, y0 = int(75 * K), int(1350 * K - 115 * K)
    bw, bh = int(280 * K), int(8 * K)
    bar = Image.new("RGB", (bw, bh))
    if CMAP is not None:
        px = bar.load()
        for x in range(bw):
            c = CMAP[int(x / (bw - 1) * 255)]
            col = tuple(int(v * 255 + 0.5) for v in c)
            for y in range(bh):
                px[x, y] = col
    mask = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw - 1, bh - 1), radius=bh // 2, fill=int(255 * legend_a))
    img.paste(bar, (x0, y0), mask)
    f_lab, f_cap = font(19), font(17)
    put_text(img, f"{T_MIN:g}{NB}°C", (x0, y0 + bh + 11 * K), f_lab, LIGHT, legend_a, shadow=0.4)
    put_text(img, f"{T_MAX:g}{NB}°C", (x0 + bw, y0 + bh + 11 * K), f_lab, LIGHT, legend_a, anchor="ra", shadow=0.4)
    put_text(img, "Température de l'eau", (x0, y0 - 35 * K), f_cap, GREY, legend_a * (1 - hud_a), shadow=0.4)
    if hud_a > 0.004:
        k = min(max((temp - T_MIN) / (T_MAX - T_MIN), 0.0), 1.0)
        mx = x0 + k * bw
        d = ImageDraw.Draw(img, "RGBA")
        d.polygon([(mx, y0 - 3 * K), (mx - 6 * K, y0 - 13 * K), (mx + 6 * K, y0 - 13 * K)], fill=(244, 246, 250, int(255 * hud_a)))
        place = GROUPS[SEG_LABEL[int(seg_now)]][1] if seg_now is not None else ""
        put_text(img, place[:1].upper() + place[1:], (x0, y0 - 100 * K), font(19), GREY, hud_a, shadow=0.4)
        put_text(img, f"t = {fr_num(t)}{NB}s", (x0, y0 - 74 * K), font(24), INK, hud_a, shadow=0.4)
        put_text(img, f"{temp:.0f}{NB}°C", (x0 + bw, y0 - 74 * K), font(24), INK, hud_a, anchor="ra", shadow=0.4)


seg_now = None


def draw_unit_label(img, text, anchor, side, alpha):
    """Label beside a unit: a short thin line from the unit edge, then the text. Never drawn on the unit."""
    ax, ay, rad = anchor
    f = font(28)
    w, h = text_size(text, f)
    gap = 18 * K
    line = 70 * K
    d = ImageDraw.Draw(img, "RGBA")
    col = (214, 220, 228, int(190 * alpha))
    if side == "below":
        y0 = ay + rad + gap
        d.line([(ax, y0), (ax, y0 + line * 0.6)], fill=col, width=max(2, int(1.6 * K)))
        put_text(img, text, (ax, y0 + line * 0.6 + 10 * K), f, INK, alpha, anchor="ma")
        return
    if side == "left":
        x0 = ax - rad - gap
        x1 = x0 - line
        tx, anc = x1 - 14 * K, "ra"
    else:
        x0 = ax + rad + gap
        x1 = x0 + 1.3 * line
        tx, anc = x1 + 14 * K, "la"
    d.line([(x0, ay), (x1, ay)], fill=col, width=max(2, int(1.6 * K)))
    put_text(img, text, (tx, ay - h / 2 + 4 * K), f, INK, alpha, anchor=anc)


def compose_frame(f, raw_dir=RAW):
    global seg_now
    t = FR["t"][f]
    im = Image.open(os.path.join(raw_dir, f"raw_{f:04d}.png")).convert("RGB")
    a = np.asarray(im).astype(np.float32) / 255.0
    a = vignette(a)
    # soft scrim behind the text zone when a caption or the end card is on screen
    top_alpha = 0.0
    for key, _tx, t0, t1, _sz, _c in TEXTS:
        top_alpha = max(top_alpha, smooth_alpha(t, t0, t1))
    top_alpha = max(top_alpha, smooth_alpha(t, T_END_CARD - 0.2, 1e9))
    if top_alpha > 0:
        h = a.shape[0]
        ramp = np.clip(1.0 - np.arange(h, dtype=np.float32) / (0.26 * h), 0, 1) ** 1.5
        a *= (1.0 - 0.38 * top_alpha * ramp)[:, None, None]
    # soft scrim behind the legend / HUD so that bright pipes never cut the text
    bot_alpha = smooth_alpha(t, 5.5, 1e9, fade=0.8)
    if bot_alpha > 0:
        h = a.shape[0]
        rampb = np.clip((np.arange(h, dtype=np.float32) - 0.78 * h) / (0.22 * h), 0, 1) ** 1.3
        a *= (1.0 - 0.55 * bot_alpha * rampb)[:, None, None]
    # dither (blue-ish noise of one 8 bit step) against banding in the dark gradients
    rng = np.random.default_rng(f)
    a = a * 255.0 + rng.random(a.shape[:2], dtype=np.float32)[..., None] - 0.5
    im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))

    # title, subtitle, captions: top left aligned block, wrapped
    for key, text, t0, t1, size, col in TEXTS:
        al = smooth_alpha(t, t0, t1)
        if al <= 0:
            continue
        f_ = font(size)
        if key == "title":
            lines = wrap(text, f_, 940 * K)
            put_text(im, "\n".join(lines), (540 * K, 110 * K), f_, col, al, anchor="ma", spacing=1.22)
        elif key == "subtitle":
            lines = wrap(text, f_, 800 * K)
            put_text(im, "\n".join(lines), (540 * K, 110 * K), f_, col, al, anchor="ma", spacing=1.3)
        else:
            lines = wrap(text, f_, 800 * K)
            put_text(im, "\n".join(lines), (75 * K, 105 * K), f_, col, al, anchor="la", spacing=1.25)
    # unit labels
    anchors = FR["anchors"][f]
    for key, text, t0, t1 in UNIT_LABELS:
        al = smooth_alpha(t, t0, t1)
        if al > 0 and key in anchors:
            side = {"vessel": "below", "sg": "left", "pump": "right"}[key]
            draw_unit_label(im, text, anchors[key], side, al)
    # end card
    ea = smooth_alpha(t, T_END_CARD, 1e9, fade=0.6)
    if ea > 0:
        f1, f2 = font(29), font(20)
        l1 = wrap(END_1, f1, 625 * K)
        put_text(im, "\n".join(l1), (75 * K, 105 * K), f1, INK, ea, anchor="la", spacing=1.3)
        y2 = 105 * K + len(l1) * f1.size * 1.3 + 22 * K
        put_text(im, "\n".join(wrap(END_2, f2, 640 * K)), (75 * K, y2), f2, GREY, ea, anchor="la")
    # legend and HUD
    hud_a = smooth_alpha(t, META["t_f0"] - 0.4, META["t_f1"] + 0.4, fade=0.5)
    legend_a = smooth_alpha(t, 5.5, 1e9, fade=0.8)
    seg_now = FR["seg"][f]
    draw_legend(im, FR["sim"][f], FR["temp"][f], hud_a, legend_a)
    return im


def _worker(f):
    return np.asarray(compose_frame(f)).tobytes()


def encode(frames, workers):
    n = len(frames)
    os.makedirs(VID, exist_ok=True)
    master = os.path.join(VID, "pwr-loop-master-2160x2700.mp4")
    small = os.path.join(VID, "pwr-loop-1080x1350.mp4")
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
        it = iter(frames)
        done = 0
        for f in it:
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
    """poster-1200x628.jpg (landscape render + title) and thumbnail-1080x1350.jpg (a frame of the film)."""
    raw = Image.open(os.path.join(VID, "poster_raw.png")).convert("RGB")
    a = vignette(np.asarray(raw).astype(np.float32) / 255.0)
    im = Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
    pw, ph = im.size
    kk = pw / 1200.0
    ft, fs = ImageFont.truetype(FONT, int(round(44 * kk))), ImageFont.truetype(FONT, int(round(19 * kk)))
    lines = wrap(TITLE, ft, 500 * kk)
    old_k = globals()["K"]
    globals()["K"] = kk  # put_text pads with K
    put_text(im, "\n".join(lines), (60 * kk, 190 * kk), ft, INK, 1.0, anchor="la", spacing=1.2)
    y2 = 190 * kk + len(lines) * ft.size * 1.2 + 30 * kk
    put_text(im, "\n".join(wrap(SUBTITLE, fs, 470 * kk)), (60 * kk, y2), fs, GREY, 1.0, anchor="la", spacing=1.35)
    globals()["K"] = old_k
    im.resize((1200, 628), Image.LANCZOS).save(os.path.join(VID, "poster-1200x628.jpg"), quality=93, subsampling=0)
    f = int(round(float(os.environ.get("THUMB_T", TD + 0.5)) * 30))
    c = compose_frame(f)
    c.resize((1080, 1350), Image.LANCZOS).save(os.path.join(VID, "thumbnail-1080x1350.jpg"), quality=93, subsampling=0)
    print("wrote poster and thumbnail (thumbnail frame", f, ")")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="")
    ap.add_argument("--out", default=os.path.join(VID, "comp"))
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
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
