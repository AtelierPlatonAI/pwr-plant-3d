"""Camera, clock and effect plan of the video (pure Python + numpy, no bpy).

Usage:
  python3 blender/video_plan.py            writes out/video/plan.json and prints the checks
  python3 blender/video_plan.py --quiet    only writes the plan

The plan has one entry per video frame (columnar JSON): video time, loop time, molecule state, camera pose,
light scale, effect envelopes. animate.py renders it, compose.py draws the HUD and the captions from it.

Timeline (video seconds):
   0.0 to 11.8   overview of the loop, slow drift (title, subtitle, three unit labels, one after the other)
  11.8 to 14.0   dive toward the pump
  14.0 to 42.5   follow the molecule for one full loop (clock about 2.85 video seconds per simulated second, varies with the speed)
  42.5 to 46.0   pull back to the overview
  46.0 to 49.5   end card, the molecule keeps looping
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pwr.geom import G  # noqa: E402

FPS = 30
T_TOTAL = 49.5
N_FRAMES = int(round(T_TOTAL * FPS))
T_DIVE = 11.8
T_F0 = 14.0           # follow starts (molecule at the pump suction, loop time 0)
T_F1 = 42.5           # follow ends (loop time = loop_time_s)
T_BACK = 46.0         # overview reached again
W, H = 2160, 2700
SENSOR_H = 36.0
ASPECT = W / H

# ---------------------------------------------------------------------------
# Molecule path
# ---------------------------------------------------------------------------
MP = json.load(open(os.path.join(ROOT, "out", "molecule_path.json")))
COL = {k: i for i, k in enumerate(MP["columns"])}
SAMP = np.array(MP["samples"], dtype=float)
LOOP = float(MP["loop_time_s"])
DT = float(MP["dt_s"])
EV = {e["name"]: float(e["t_s"]) for e in MP["events"]}
SEG = MP["segments"]
SEG_NAMES = MP["segment_names"]


def _periodic_spline(values):
    """Catmull-Rom sampler on the loop (period LOOP) of an (n, k) array sampled every DT."""
    v = np.asarray(values, dtype=float)
    n = len(v)

    def f(s):
        u = (s % LOOP) / DT
        i = int(math.floor(u)) % n
        w = u - math.floor(u)
        p0, p1, p2, p3 = v[(i - 1) % n], v[i], v[(i + 1) % n], v[(i + 2) % n]
        return 0.5 * ((2 * p1) + (-p0 + p2) * w + (2 * p0 - 5 * p1 + 4 * p2 - p3) * w * w + (-p0 + 3 * p1 - 3 * p2 + p3) * w ** 3)

    return f


_pos = _periodic_spline(SAMP[:, 1:4])
_temp = _periodic_spline(SAMP[:, COL["temp_c"]:COL["temp_c"] + 1])
_spd = _periodic_spline(SAMP[:, COL["speed_ms"]:COL["speed_ms"] + 1])


def mol_pos(s):
    return _pos(s)


def mol_temp(s):
    return float(_temp(s)[0])


def mol_state(s):
    return 1 if EV["n16_birth"] <= (s % LOOP) < EV["n16_decay"] else 0


def seg_index(s):
    u = s % LOOP
    k = 0
    for i, sg in enumerate(SEG):
        if u >= sg["t_enter_s"] - 1e-9:
            k = i
    return k


# ---------------------------------------------------------------------------
# Video clock: loop time as a function of video time
# ---------------------------------------------------------------------------
def _build_clock():
    """rate(s) = video seconds per simulated second, periodic. About 3 on average, longer where the water
    moves fast (nozzles, hot leg: the camera would have to race), shorter near the two N-16 events."""
    ss = np.arange(0.0, LOOP, 0.005)
    v = np.array([float(_spd(s)[0]) for s in ss])
    k = int(round(0.25 / 0.005))
    kern = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    kern /= kern.sum()
    vp = np.concatenate([v[-3 * k:], v, v[:3 * k]])
    vs = np.convolve(vp, kern, mode="valid")[: len(v)]
    rate = np.clip(3.0 * (vs / 6.0) ** 0.6, 2.0, 5.2)
    for ev, width, gain in ((EV["n16_birth"], 0.40, 0.55), (EV["n16_decay"], 0.35, 0.55)):
        rate = rate * (1.0 + gain * np.exp(-0.5 * ((ss - ev) / width) ** 2))
    total = float(np.sum(rate) * 0.005)
    rate *= (T_F1 - T_F0) / total
    cum = np.concatenate([[0.0], np.cumsum(rate) * 0.005])[: len(ss) + 1]
    return ss, rate, cum


_SS, _RATE, _CUM = _build_clock()
VIDEO_PER_LOOP = float(_CUM[-1])


def video_of_sim(s):
    """Video time (s) at which loop time s (unwrapped) is reached."""
    k = math.floor(s / LOOP)
    u = s - k * LOOP
    return T_F0 + k * VIDEO_PER_LOOP + float(np.interp(u, np.arange(len(_CUM)) * 0.005, _CUM))


_V_GRID = None


def sim_of_video(t):
    """Unwrapped loop time at video time t (periodic extension before and after the follow)."""
    k = math.floor((t - T_F0) / VIDEO_PER_LOOP)
    u = (t - T_F0) - k * VIDEO_PER_LOOP
    return k * LOOP + float(np.interp(u, _CUM, np.arange(len(_CUM)) * 0.005))


# ---------------------------------------------------------------------------
# Camera math
# ---------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def cam_basis(pos, tgt):
    f = unit(np.asarray(tgt) - np.asarray(pos))
    r = unit(np.cross(f, [0, 0, 1.0]))
    u = np.cross(r, f)
    return f, r, u


def project(pos, tgt, lens, p):
    """NDC (x right, y up, frame = [-1, 1]) and depth of a world point for the Blender camera of animate.py."""
    f, r, u = cam_basis(pos, tgt)
    d = np.asarray(p) - np.asarray(pos)
    dep = float(d @ f)
    if dep <= 0.05:
        return None
    tv = (SENSOR_H / 2.0) / lens
    return float(d @ r) / dep / (tv * ASPECT), float(d @ u) / dep / tv, dep


def spherical(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def gsmooth(a, sigma):
    """Gaussian smoothing along axis 0 (sigma in samples), edge values replicated."""
    a = np.asarray(a, float)
    if sigma <= 1e-6:
        return a.copy()
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)])
    out = np.zeros_like(a)
    for j in range(a.shape[1] if a.ndim > 1 else 1):
        col = pad[:, j] if a.ndim > 1 else pad
        res = np.convolve(col, k, mode="valid")
        if a.ndim > 1:
            out[:, j] = res
        else:
            out = res
    return out


def pchip(xs, ys):
    """Monotone cubic Hermite interpolant through (xs, ys), clamped outside."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    from scipy.interpolate import PchipInterpolator
    f = PchipInterpolator(xs, ys, extrapolate=False)
    return lambda x: float(f(min(max(x, xs[0]), xs[-1])))


def hermite_path(ts, vals, m0, m1):
    """Cubic Hermite through vals (n, k) at times ts with end slopes m0, m1, interior slopes by Catmull-Rom."""
    ts = np.asarray(ts, float)
    vals = np.asarray(vals, float)
    n = len(ts)
    m = np.zeros_like(vals)
    for i in range(1, n - 1):
        m[i] = (vals[i + 1] - vals[i - 1]) / (ts[i + 1] - ts[i - 1])
    m[0], m[-1] = m0, m1

    def f(t):
        t = min(max(t, ts[0]), ts[-1])
        i = int(np.searchsorted(ts, t, side="right") - 1)
        i = min(max(i, 0), n - 2)
        h = ts[i + 1] - ts[i]
        s = (t - ts[i]) / h
        return ((2 * s ** 3 - 3 * s ** 2 + 1) * vals[i] + (s ** 3 - 2 * s ** 2 + s) * h * m[i]
                + (-2 * s ** 3 + 3 * s ** 2) * vals[i + 1] + (s ** 3 - s ** 2) * h * m[i + 1])

    return f


# ---------------------------------------------------------------------------
# Follow shot control (keys in loop time)
# ---------------------------------------------------------------------------
# One row per key: (loop time s, camera azimuth deg, elevation deg, distance m, lens mm, lead m, aim z offset m)
# Azimuth is the direction from the aim point to the camera (0 = +x, -90 = -y). The cutaway of the scene opens toward
# the -y side (cut_frames face_az -82, vessel wedge az -105..25), so every key stays on that side.
FOLLOW_KEYS = [
    (0.00, -80, 22, 6.5, 40, 0.5, 0.2),
    (0.30, -70, 35, 7.0, 40, 0.5, 0.0),
    (0.60, -75, 32, 7.5, 40, 0.6, 0.0),
    (0.95, -72, 40, 8.0, 40, 0.6, 0.0),
    (1.30, -58, 18, 8.0, 40, 0.0, 0.0),
    (1.80, -52, 12, 7.5, 40, 0.0, 0.0),
    (2.30, -55, 8, 6.5, 40, 0.3, 0.0),
    (2.70, -56, 22, 6.5, 40, 0.4, 0.0),
    (3.10, -57, 34, 6.8, 40, 0.5, 0.0),
    (3.80, -62, 32, 8.0, 40, 0.8, 0.0),
    (4.30, -80, 62, 10.0, 40, 1.0, 0.0),
    (4.75, -88, 62, 10.0, 40, 1.0, 0.0),
    (5.20, -85, 25, 7.5, 40, 0.5, 0.0),
    (5.70, -88, 10, 5.5, 40, 0.5, 0.8),
    (6.30, -90, 10, 6.5, 40, 0.0, 1.0),
    (6.90, -90, 8, 8.0, 40, 0.0, 0.0),
    (7.50, -90, 10, 6.0, 40, 0.0, -0.8),
    (8.40, -88, 14, 6.0, 40, 0.0, 0.0),
    (8.90, -82, 28, 7.5, 40, 1.0, 0.0),
    (9.40, -78, 30, 8.0, 40, 1.0, 0.0),
    (9.99, -80, 22, 6.5, 40, 0.5, 0.2),
]

# Overview camera (the validated still, with a slow drift)
OV_A = dict(tgt=(6.2, -2.0, 10.8), az=-86.0, el=54.0, dist=64.0, lens=85.0)
OV_B = dict(tgt=(6.2, -2.0, 10.3), az=-78.0, el=50.0, dist=59.0, lens=85.0)


def overview_pose(t):
    """Slow drift of the overview, as a smooth function of video time over the whole film (0 to T_TOTAL)."""
    s = 0.5 - 0.5 * math.cos(math.pi * min(max(t / T_TOTAL, 0.0), 1.0))
    # ease: use a mild S curve so the drift never stops abruptly nor accelerates
    w = 0.5 * s + 0.5 * (t / T_TOTAL)
    tgt = np.array(OV_A["tgt"]) * (1 - w) + np.array(OV_B["tgt"]) * w
    az = OV_A["az"] * (1 - w) + OV_B["az"] * w
    el = OV_A["el"] * (1 - w) + OV_B["el"] * w
    dist = OV_A["dist"] * (1 - w) + OV_B["dist"] * w
    lens = OV_A["lens"]
    pos = tgt + spherical(az, el) * dist
    return pos, tgt, lens


def key_curves():
    ks = np.array(FOLLOW_KEYS, float)
    names = ("az", "el", "dist", "lens", "lead", "dz")
    return {n: pchip(ks[:, 0], ks[:, 1 + i]) for i, n in enumerate(names)}


def follow_frames():
    """Camera pose per video frame inside the follow (T_F0 - pad to T_F1 + pad), smoothed target, anticipated turns."""
    pad = 1.6
    f0 = int(math.floor((T_F0 - pad) * FPS))
    f1 = int(math.ceil((T_F1 + pad) * FPS))
    fr = np.arange(f0, f1 + 1)
    ts = fr / FPS
    sims = np.array([sim_of_video(t) for t in ts])
    P = np.array([mol_pos(s) for s in sims])
    cur = key_curves()
    base = gsmooth(P, 0.55 * FPS)
    base[:, 2] = gsmooth(P[:, 2:3], 0.8 * FPS)[:, 0]
    aim = gsmooth(P, 0.16 * FPS)
    hv = gsmooth(P, 0.8 * FPS)
    head = np.gradient(hv, axis=0)
    nrm = np.linalg.norm(head, axis=1)
    head = np.where(nrm[:, None] > 1e-5, head / np.maximum(nrm[:, None], 1e-9), 0.0)
    out = {}
    for i, t in enumerate(ts):
        s = sims[i]
        u = s % LOOP if s >= 0 else s % LOOP
        # loop time of the keys, continuous at the ends (the keys at 0 and 9.99 match)
        az, el, dist, lens = cur["az"](u), cur["el"](u), cur["dist"](u), cur["lens"](u)
        lead, dz = cur["lead"](u), cur["dz"](u)
        h = head[i]
        a = aim[i] + h * lead + np.array([0, 0, dz])
        b = base[i] + h * lead + np.array([0, 0, dz])
        pos = b + spherical(az, el) * dist
        out[int(fr[i])] = (pos, a, lens)
    return out


def blend(a, b, w):
    return a * (1 - w) + b * w


def camera_track():
    """Camera pose for every frame of the film: (pos, tgt, lens)."""
    fol = follow_frames()
    fa, fb = int(round(T_F0 * FPS)), int(round(T_F1 * FPS))
    frames = {}
    # follow
    for f in range(fa, fb + 1):
        frames[f] = fol[f]

    def vec(pose):
        return np.concatenate([pose[0], pose[1], [math.log(pose[2])]])

    def slope(fn, t, h=1.0 / FPS):
        return (vec(fn(t + h)) - vec(fn(t - h))) / (2 * h)

    def fol_fn(t):
        f = t * FPS
        f0 = int(math.floor(f))
        w = f - f0
        a, b = fol[f0], fol[min(f0 + 1, fb + int(1.6 * FPS))]
        return tuple(blend(np.asarray(a[i]), np.asarray(b[i]), w) if i < 2 else a[i] * (1 - w) + b[i] * w for i in range(3))

    # dive: overview(T_DIVE) -> follow(T_F0)
    d0 = vec(overview_pose(T_DIVE))
    d1 = vec(fol[fa])
    m0 = slope(overview_pose, T_DIVE)
    m1 = slope(fol_fn, T_F0)
    pa = overview_pose(T_DIVE)
    mid_t = 0.5 * (T_DIVE + T_F0)
    mid = 0.5 * (d0 + d1)
    # the middle key lifts the path a little so the camera does not cut through the pipes
    mid[2] += 2.0
    dive = hermite_path([T_DIVE, mid_t, T_F0], [d0, mid, d1], m0, m1)
    # pull back: follow(T_F1) -> overview(T_BACK)
    e0 = vec(fol[fb])
    e1 = vec(overview_pose(T_BACK))
    n0 = slope(fol_fn, T_F1)
    n1 = slope(overview_pose, T_BACK)
    mid_e = 0.5 * (T_F1 + T_BACK)
    mide = 0.5 * (e0 + e1)
    mide[2] += 4.0
    back = hermite_path([T_F1, mid_e, T_BACK], [e0, mide, e1], n0, n1)

    def to_pose(v):
        return np.array(v[0:3]), np.array(v[3:6]), math.exp(v[6])

    for f in range(N_FRAMES):
        t = f / FPS
        if f in frames:
            continue
        if t < T_DIVE:
            frames[f] = overview_pose(t)
        elif t < T_F0:
            frames[f] = to_pose(dive(t))
        elif t <= T_BACK and t > T_F1:
            frames[f] = to_pose(back(t))
        else:
            frames[f] = overview_pose(t)
    return frames


def vec7(p):
    return np.concatenate([p[0], p[1], [math.log(p[2])]])


# ---------------------------------------------------------------------------
# Lights and molecule size
# ---------------------------------------------------------------------------
def light_scale(dist):
    return float(min(max(0.30 + 0.026 * dist, 0.50), 1.75))


def mol_px_radius(t):
    """Radius of the molecule disc on the 2700 px high frame: larger on the overview, firm in the follows."""
    if t < T_DIVE:
        return 17.0
    if t < T_F0:
        w = (t - T_DIVE) / (T_F0 - T_DIVE)
        w = w * w * (3 - 2 * w)
        return 17.0 * (1 - w) + 30.0 * w
    if t <= T_F1:
        return 30.0
    if t < T_BACK:
        w = (t - T_F1) / (T_BACK - T_F1)
        w = w * w * (3 - 2 * w)
        return 30.0 * (1 - w) + 17.0 * w
    return 17.0


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------
def event_times():
    """Video times of the two events inside the follow."""
    return video_of_sim(EV["n16_birth"]), video_of_sim(EV["n16_decay"])


def envelope(age, rise, fall):
    if age < 0 or age > rise + fall:
        return 0.0
    if age < rise:
        return age / rise
    w = (age - rise) / fall
    return (1 - w) ** 2


# Overview anchors of the unit labels (world point the label sits beside, side of the label)
UNIT_ANCHORS = {
    "vessel": dict(point=(0.0, 0.0, -7.2), side="below", radius=1.2),
    "sg": dict(point=(G("steam_generator.axis_x"), 0.0, 14.0), side="left", radius=2.6),
    "pump": dict(point=(G("pump.axis_x"), G("pump.axis_y"), 3.5), side="right", radius=1.5),
}

CAPTION_BIRTH_LEAD = 0.5  # the caption appears this long before the event (video s)


def plan():
    cam = camera_track()
    tb, td = event_times()
    cols = {k: [] for k in ("t", "sim", "mol", "temp", "state", "seg", "cam", "tgt", "lens", "lscale", "mr", "fb", "fd", "shell", "shell_a", "hud", "anchors")}
    for f in range(N_FRAMES):
        t = f / FPS
        pos, tgt, lens = cam[f]
        s = sim_of_video(t)
        m = mol_pos(s)
        dm = float(np.linalg.norm(np.asarray(m) - pos))
        tv = (SENSOR_H / 2.0) / lens
        # screen-constant radius: px_r px on the frame of H px, vertical half angle tan = 1 / (2 * lens / SENSOR_H)
        mr = dm * tv * mol_px_radius(t) / (H / 2.0)
        cols["t"].append(round(t, 4))
        cols["sim"].append(round(s % LOOP, 4))
        cols["mol"].append([round(float(x), 4) for x in m])
        cols["temp"].append(round(mol_temp(s), 2))
        cols["state"].append(mol_state(s) if T_F0 - 0.5 <= t <= T_F1 + 0.5 else 0)
        cols["seg"].append(seg_index(s))
        cols["cam"].append([round(float(x), 4) for x in pos])
        cols["tgt"].append([round(float(x), 4) for x in tgt])
        cols["lens"].append(round(float(lens), 3))
        cols["lscale"].append(round(light_scale(float(np.linalg.norm(np.asarray(tgt) - pos))), 4))
        cols["mr"].append(round(mr, 5))
        # effects (only inside the follow, the loop is in the overview before and after)
        in_follow = T_F0 - 0.5 <= t <= T_F1 + 0.5
        cols["fb"].append(round(envelope(t - tb, 0.10, 0.75), 4) if in_follow else 0.0)
        cols["fd"].append(round(envelope(t - td, 0.10, 0.75), 4) if in_follow else 0.0)
        a = t - td
        cols["shell"].append(round(max(a, 0.0), 4))
        cols["shell_a"].append(round(max(0.0, 1.0 - a / 0.9) if 0 <= a <= 0.9 and in_follow else 0.0, 4))
        cols["hud"].append(1 if T_F0 - 0.3 <= t <= T_F1 + 0.3 else 0)
        anc = {}
        if t < T_BACK + 4:
            for name, u in UNIT_ANCHORS.items():
                pr = project(pos, tgt, lens, u["point"])
                if pr is not None:
                    anc[name] = [round((pr[0] * 0.5 + 0.5) * W, 1), round((0.5 - pr[1] * 0.5) * H, 1),
                                 round(u["radius"] / pr[2] / ((SENSOR_H / 2.0) / lens) * (H / 2.0), 1)]
        cols["anchors"].append(anc)
    meta = dict(fps=FPS, n=N_FRAMES, width=W, height=H, t_total=T_TOTAL, t_dive=T_DIVE, t_f0=T_F0, t_f1=T_F1, t_back=T_BACK,
                loop_time_s=LOOP, birth_video_s=tb, decay_video_s=td, events=EV,
                segments=[dict(name=s["name"], label_fr=s["label_fr"], t_enter_s=s["t_enter_s"], t_exit_s=s["t_exit_s"],
                               video_enter_s=video_of_sim(s["t_enter_s"]), video_exit_s=video_of_sim(s["t_exit_s"])) for s in SEG])
    return dict(meta=meta, frames=cols)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check(pl):
    fr = pl["frames"]
    m = pl["meta"]
    a, b = int(round(m["t_f0"] * FPS)), int(round(m["t_f1"] * FPS))
    n = b - a + 1
    outside = 0
    off_central = 0
    worst = []
    for f in range(a, b + 1):
        pr = project(np.array(fr["cam"][f]), np.array(fr["tgt"][f]), fr["lens"][f], fr["mol"][f])
        if pr is None or abs(pr[0]) > 0.92 or abs(pr[1]) > 0.94:
            outside += 1
            worst.append((fr["t"][f], None if pr is None else (round(pr[0], 2), round(pr[1], 2))))
        elif abs(pr[0]) > 1 / 3 or abs(pr[1]) > 1 / 3 + 0.17:
            off_central += 1
    print(f"follow frames {n}: molecule outside the frame (|x|>0.92 or |y|>0.94): {outside} ({100 * outside / n:.1f} %), outside the central third: {off_central}")
    for w in worst[:12]:
        print("   outside at", w)
    cam = np.array(fr["cam"])
    sp = np.linalg.norm(np.diff(cam, axis=0), axis=1) * FPS
    acc = np.abs(np.diff(sp)) * FPS
    print(f"camera speed max {sp.max():.1f} m/s at t={sp.argmax() / FPS:.2f}; acceleration max {acc.max():.1f} m/s2 at t={acc.argmax() / FPS:.2f}")
    tgt = np.array(fr["tgt"])
    sp2 = np.linalg.norm(np.diff(tgt, axis=0), axis=1) * FPS
    print(f"aim speed max {sp2.max():.1f} m/s at t={sp2.argmax() / FPS:.2f}")
    mol = np.array(fr["mol"])
    spm = np.linalg.norm(np.diff(mol, axis=0), axis=1) * FPS
    print(f"molecule speed on screen clock: max {spm[a:b].max():.1f} m/s (video time), mean {spm[a:b].mean():.1f}")
    print(f"birth at video {m['birth_video_s']:.2f} s, decay at {m['decay_video_s']:.2f} s; loop takes {VIDEO_PER_LOOP:.2f} video s")
    for sg in m["segments"]:
        print(f"   {sg['name']:18s} video {sg['video_enter_s']:6.2f} to {sg['video_exit_s']:6.2f} ({sg['video_exit_s'] - sg['video_enter_s']:.2f} s)")


def main():
    pl = plan()
    out = os.path.join(ROOT, "out", "video")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "plan.json"), "w") as fh:
        json.dump(pl, fh, separators=(",", ":"))
    if "--quiet" not in sys.argv:
        check(pl)
    print("wrote", os.path.join(out, "plan.json"))


if __name__ == "__main__":
    main()
