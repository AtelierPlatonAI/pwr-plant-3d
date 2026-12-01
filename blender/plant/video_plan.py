"""Plan of the whole plant film (pure Python + numpy + scipy, no bpy): one record per video frame.

Usage:
  python3 blender/plant/video_plan.py            writes out/video/plan.json and prints the checks
  python3 blender/plant/video_plan.py --quiet    only writes the plan

The plan holds, for every frame: camera pose (orbit keys, molecule follow with smoothed target), shot profile (what is rendered),
look (blue hour <-> studio), reveal fractions, lights, molecules (own simulated clock each), relay pulses, rotor angle,
HUD, captions and anchors of the labels. animate.py renders it, compose.py draws the texts from it.

Timeline (video seconds, 30 fps, 100 s):
   0.0 to  7.0   street view at blue hour, then the rise to the aerial overview (title, subtitle)
   7.0 to 15.3   reveal: shells leave module by module, the interiors light up, three circuit labels
  14.3 to 21.3   long dive: aerial -> containment cut -> core (Cherenkov) -> fuel insert
  21.3 to 28.0   fuel assembly, rod, pellet, fission schematic, temperatures
  28.0 to 44.4   m1 (primary) from the fuel insert to the U-tube handoff
  44.4 to 47.5   relay 1 (heat pulse through the tube wall)
  47.5 to 72.0   m2 (secondary) from the SG bundle to the condenser handoff
  72.0 to 74.8   relay 2 (droplet on a cold tube, pulse into the tube water)
  74.8 to 93.5   m3 (cooling water) from the condenser tube to the plume
  93.5 to 100    pull back to the overview, all three molecules keep moving, end card
"""
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

FPS = 30
T_TOTAL = 100.0
N_FRAMES = int(round(T_TOTAL * FPS))
W, H = 2160, 2700
SENSOR_H = 36.0
ASPECT = W / H
G0 = -4.0                      # plant grade (plant.json site.grade_z)
NB = " "                  # no-break space (before units, thousands)


def fr_num(x, nd=1):
    return f"{x:.{nd}f}"


def fr_int(x):
    """Integer with a comma as thousands separator (English)."""
    return f"{int(round(x)):,}"


# ---------------------------------------------------------------------------
# Molecule tracks
# ---------------------------------------------------------------------------
from tracks import Track, load_tracks  # noqa: E402


TR = load_tracks()

# ---------------------------------------------------------------------------
# Clocks: (simulated s of the molecule, video s) waypoints, monotone cubic in between
# ---------------------------------------------------------------------------
CLOCK_PTS = {
    # m1: fuel insert (sim 0.40) to handoff_1 (sim 4.32); the molecule appears at the insert
    "m1": [(0.40, 28.0), (0.60, 29.8), (0.842, 32.2), (2.254, 35.2), (2.775, 36.9), (3.433, 39.0), (4.321, 44.4)],
    # m2: bubble born at the tube at 47.5; HP turbine (0.062 s) takes 3 s, LP (0.088 s) 2 s
    "m2": [(0.0, 47.5), (2.26, 52.3), (3.348, 53.7), (4.064, 54.6), (5.844, 56.4), (7.13, 58.4), (7.725, 59.5), (7.787, 62.5),
           (8.445, 63.6), (10.857, 66.0), (11.912, 67.1), (12.0, 69.2), (12.05, 70.6), (12.345, 70.95), (12.3472, 71.8), (12.3488, 72.9)],
    # m3: tube (7 m) and outlet box, 105 s of buried pipe in 2.6 s, riser and distribution, fill film, air in the tower, plume
    "m3": [(0.0, 74.8), (6.56, 77.1), (7.756, 78.0), (112.225, 80.6), (160.526, 83.6), (160.713, 83.7), (169.805, 85.8),
           (204.196, 89.6), (294.972, 93.5)],
}
_CLK = {k: PchipInterpolator([p[1] for p in v], [p[0] for p in v], extrapolate=False) for k, v in CLOCK_PTS.items()}
_CLK_RANGE = {k: (v[0][1], v[-1][1]) for k, v in CLOCK_PTS.items()}


def sim_of_video(name, t):
    a, b = _CLK_RANGE[name]
    return float(_CLK[name](min(max(t, a), b)))


def rate_of_video(name, t):
    """Video seconds per simulated second."""
    a, b = _CLK_RANGE[name]
    d = float(_CLK[name].derivative()(min(max(t, a + 1e-3), b - 1e-3)))
    return 1.0 / max(d, 1e-9)


# Which molecule the camera follows when (video s)
FOLLOW_RANGES = [(27.0, 47.5, "m1"), (47.5, 74.8, "m2"), (74.8, 94.0, "m3")]
# Molecule visibility windows: (name, t_on, t_off, fade s)
MOL_WINDOWS = [("m1", 28.0, 46.6, 0.3), ("m2", 47.4, 74.0, 0.3), ("m3", 74.6, 93.4, 0.3)]
# End overview laps (a new molecule per circuit, same tracks at a fixed clock)
LAP_T0 = 93.4


# ---------------------------------------------------------------------------
# Camera rows. Orbit parametrization: target, azimuth (deg, direction target -> camera, 0 = +x, -90 = -y), elevation, distance, lens.
# tgt None = follow the molecule of FOLLOW_RANGES (smoothed, plus lead m along its heading and dz m).
# ---------------------------------------------------------------------------
def R(t, tgt, az, el, dist, lens, shift=0.0, lead=0.0, dz=0.0, gain=1.4, cher=None, rk=0.07, off=(0.0, 0.0, 0.0)):
    return dict(t=t, tgt=tgt, az=az, el=el, dist=dist, lens=lens, shift=shift, lead=lead, dz=dz, gain=gain, cher=cher, rk=rk, off=off)


AER_T = (185.0, 65.0, G0 + 60.0)
CUT_T = 70.95                  # camera cut (video s): LP exhaust -> close-up of handoff 2
H2_TGT = tuple(TR["m2"].pos(TR["m2"].events["handoff_2"]) + np.array([0.0, 0.0, 0.07]))
FI = TR["m1"].pos(TR["m1"].events["fuel_insert"])
ROWS = [
    # street, rise, aerial, reveal drift
    R(0.0, (30.0, 1000.0, G0 + 1.7), -90, 0.0, 1340, 30, shift=0.14),
    R(3.4, (150.0, 1000.0, G0 + 1.7), -90, 0.0, 1340, 28, shift=0.14),
    R(7.0, AER_T, -80, 18.4, 632, 30),
    R(10.8, AER_T, -76, 20.0, 600, 30),
    R(14.3, (170.0, 50.0, G0 + 45.0), -72, 24.0, 560, 30),
    # dive: aerial -> containment -> core -> fuel insert
    R(16.6, (20.0, 0.0, 10.0), -88, 28.0, 80, 35, gain=1.6),
    R(18.4, (0.0, 0.0, -2.0), -80, 16.0, 14, 40, gain=1.6, cher=0.32),
    R(19.7, (0.3, 0.0, -2.8), -70, 12.0, 4.0, 50, gain=1.4, cher=0.16),
    R(21.3, tuple(FI + np.array([0, 0, 0.05])), -62, 14.0, 0.9, 80, gain=1.0, cher=0.03),
    R(23.2, tuple(FI + np.array([0, 0, 0.004])), -58, 12.0, 0.17, 120, shift=-0.12, gain=1.0, cher=0.02),
    R(25.5, tuple(FI + np.array([0, 0, 0.004])), -54, 11.0, 0.17, 120, shift=-0.12, gain=1.0, cher=0.02),
    R(27.0, tuple(FI + np.array([0, 0, 0.004])), -52, 11.0, 0.17, 120, gain=1.0, cher=0.02),
    # m1 follow
    R(28.0, None, -52, 11.0, 0.17, 120, gain=1.0, cher=0.02),
    R(29.8, None, -66, 14.0, 0.7, 80, gain=1.0, cher=0.02),
    R(31.2, None, -75, 18.0, 2.2, 50, gain=1.2, cher=0.10),
    R(32.6, None, -85, 22.0, 5.0, 40, gain=1.6, cher=0.32),
    R(34.2, None, -95, 22.0, 6.5, 40, gain=1.6),
    R(35.8, None, -100, 24.0, 8.0, 40, lead=1.5, gain=1.6),
    R(37.2, None, -110, 24.0, 7.0, 40, lead=1.5, gain=1.6),
    R(38.8, None, -125, 18.0, 5.0, 40, gain=1.4),
    R(40.7, None, -135, 10.0, 3.0, 50, gain=1.2),
    R(43.0, None, -135, 8.0, 1.2, 70, gain=1.0),
    R(44.4, None, -135, 6.0, 0.34, 100, gain=1.0),
    # relay 1 and m2 in the bundle
    R(47.5, None, -135, 6.0, 0.34, 100, gain=1.0),
    R(50.0, None, -135, 8.0, 1.2, 70, gain=1.0),
    R(52.0, None, -135, 9.0, 3.0, 50, gain=1.4),
    R(54.0, None, -135, 9.0, 7.0, 50, gain=1.8),
    R(55.8, None, -130, 12.0, 8.0, 50, lead=2.0, gain=1.8),
    R(57.4, None, -100, 18.0, 16.0, 45, lead=4.0, gain=1.8),
    R(58.9, None, -95, 20.0, 12.0, 45, lead=3.0, gain=1.8),
    # HP turbine, crossunder, MSR, crossover, LP
    R(60.5, None, -70, 25.0, 2.6, 50, lead=0.4, gain=1.0),
    R(62.2, None, -70, 25.0, 2.6, 50, lead=0.4, gain=1.0),
    R(63.6, None, -100, 25.0, 6.0, 45, lead=1.5, gain=1.4),
    R(65.6, None, -95, 25.0, 6.0, 45, lead=1.0, gain=1.4),
    R(67.1, None, -85, 25.0, 6.0, 45, lead=1.0, gain=1.4),
    R(68.2, None, -80, 25.0, 3.0, 50, lead=0.5, gain=1.0),
    # a short look at the generator (the molecule stays in the frame, on the left), then the drop to the condenser
    R(69.6, None, -88, 12.0, 38.0, 30, gain=1.8, off=(14.0, 0.0, 1.0)),
    R(70.9, None, -85, 14.0, 30.0, 30, gain=1.8, off=(10.0, 0.0, 0.0)),
    # hard cut at CUT_T: from the LP exhaust (generator look) straight to the close-up of handoff 2 (no wide view of the tube bundle)
    R(70.95, H2_TGT, -57.0, 41.0, 0.55, 80),
    R(74.4, H2_TGT, -57.0, 41.0, 0.55, 80),
    R(74.8, None, -57.0, 41.0, 0.36, 80, gain=1.0),
    R(76.2, None, -60.0, 35.0, 1.2, 60, lead=0.5, gain=1.0),
    R(77.2, None, -75.0, 45.0, 6.0, 45, lead=1.5, gain=1.4),
    # buried pipe (seen from above, blue hour back on), riser, distribution, spray and fill
    R(78.2, None, -80, 55.0, 28.0, 40, lead=4.0, gain=1.6),
    R(79.6, None, -75, 50.0, 45.0, 40, lead=8.0, gain=1.6),
    R(81.0, None, -75, 42.0, 40.0, 40, lead=6.0, gain=1.6),
    R(82.2, None, -80, 35.0, 12.0, 40, lead=2.0, gain=1.6),
    R(83.7, None, -60, 20.0, 4.0, 50, lead=0.5, gain=2.2),
    R(84.5, None, -55, 10.0, 1.2, 70, lead=0.2, gain=5.0),
    R(85.0, None, -50, 6.0, 0.55, 85, lead=0.0, gain=7.0),
    R(85.95, None, -50, 6.0, 0.55, 85, lead=0.0, gain=7.0),
    # air in the tower, plume
    R(86.8, None, -60, 20.0, 5.0, 40, lead=1.0, gain=1.8),
    R(88.6, None, -60, 18.0, 25.0, 35, lead=4.0, gain=1.8),
    R(90.0, None, -70, 18.0, 70.0, 35, lead=10.0, gain=1.6),
    R(91.8, None, -75, 16.0, 220.0, 30, lead=20.0, gain=1.6),
    # pull back to the overview and pause with a slow drift
    R(94.0, (230.0, 100.0, G0 + 70.0), -80, 18.0, 560, 30),
    R(97.0, AER_T, -78, 20.0, 600, 30),
    R(100.0, AER_T, -74, 22.0, 580, 30),
]


# ---------------------------------------------------------------------------
# Profiles (what is rendered), looks and reveal
# ---------------------------------------------------------------------------
PROFILES = [(0.0, "ext"), (7.0, "all"), (18.2, "nuc"), (54.5, "inner"), (62.8, "turb"), (77.4, "tower"), (83.0, "fill"), (88.4, "all")]
REVEAL = {"nuclear": (7.0, 8.8), "turbine": (9.3, 11.0), "site": (11.2, 12.8)}     # shells leave
LIGHT_UP = {"nuclear": (8.2, 9.5), "turbine": (10.4, 11.5), "site": (12.2, 13.2)}  # rig gain of the module interiors 0 -> 1
LINK_ALL_AT = 15.0                      # before: each module lit by its own rig copy
LOOK_KEYS = [(0.0, 1.0), (15.4, 1.0), (18.0, 0.0), (76.8, 0.0), (78.2, 1.0), (81.4, 1.0), (83.2, 0.15), (86.8, 0.3), (88.2, 0.3), (91.0, 1.0), (100.0, 1.0)]
RT_OFF = {"nuc", "inner", "turb", "tower", "fill"}              # screen space ray tracing off in the studio close-ups with the molecule


def profile_at(t):
    name = PROFILES[0][1]
    for t0, n in PROFILES:
        if t >= t0:
            name = n
    return name


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return smoothstep((t - a) / (b - a))


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def sph(az_deg, el_deg):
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
    out = np.zeros_like(a)
    for j in range(a.shape[1]):
        pad = np.concatenate([np.repeat(a[:1, j], r), a[:, j], np.repeat(a[-1:, j], r)])
        out[:, j] = np.convolve(pad, k, mode="valid")
    return out


def pchip(xs, ys):
    f = PchipInterpolator(xs, ys, extrapolate=False)
    lo, hi = xs[0], xs[-1]
    return lambda x: f(np.clip(x, lo, hi))


def _dist_lens_fn():
    """(distance, lens) of the keyed orbit camera at video time t (one pchip per side of the cut), used by the follow leash."""
    segs = []
    for rows in ([r for r in ROWS if r["t"] < CUT_T], [r for r in ROWS if r["t"] >= CUT_T]):
        ts = [r["t"] for r in rows]
        segs.append((pchip(ts, np.log([r["dist"] for r in rows])), pchip(ts, np.log([r["lens"] for r in rows]))))

    def fn(t):
        d, l = segs[1] if t >= CUT_T else segs[0]
        return float(math.exp(d(t))), float(math.exp(l(t)))
    return fn


LEASH = 0.20          # the aim never lags the molecule by more than this fraction of the half frame (keeps it in the central third)


def leash(P, aim, f0):
    """Pull the smoothed aim toward the molecule where it would let the molecule drift out of the central third."""
    fn = _dist_lens_fn()
    out = aim.copy()
    for i in range(len(P)):
        d, lens = fn((f0 + i) / FPS)
        lim = LEASH * d * (SENSOR_H / 2.0) / lens * ASPECT
        off = P[i] - aim[i]
        n = float(np.linalg.norm(off))
        if n > lim:
            out[i] = P[i] - off / n * lim
    return gsmooth(out, 0.05 * FPS)


def follow_series():
    """Per follow range: smoothed positions on the frame grid (aim, base, heading) of the molecule, padded by 3 sigma."""
    out = []
    for t0, t1, name in FOLLOW_RANGES:
        pad = 2.0
        f0, f1 = int(math.floor((t0 - pad) * FPS)), int(math.ceil((t1 + pad) * FPS))
        fr = np.arange(f0, f1 + 1)
        P = np.array([TR[name].pos(sim_of_video(name, f / FPS)) for f in fr])
        aim = leash(P, gsmooth(P, 0.16 * FPS), f0)
        base = gsmooth(P, 0.50 * FPS)
        hv = gsmooth(P, 0.8 * FPS)
        head = np.gradient(hv, axis=0)
        nrm = np.linalg.norm(head, axis=1)
        head = np.where(nrm[:, None] > 1e-6, head / np.maximum(nrm[:, None], 1e-9), 0.0)
        out.append(dict(t0=t0, t1=t1, name=name, f0=f0, aim=aim, base=base, head=head))
    return out


FOLLOW = follow_series()


def follow_at(f):
    """(aim, base, heading, weight of this range) at frame f. Frames between two ranges use the one that is closest."""
    for s in FOLLOW:
        if s["t0"] <= f / FPS < s["t1"]:
            i = f - s["f0"]
            return s["aim"][i], s["base"][i], s["head"][i]
    s = FOLLOW[-1] if f / FPS >= FOLLOW[-1]["t1"] else FOLLOW[0]
    i = min(max(f - s["f0"], 0), len(s["aim"]) - 1)
    return s["aim"][i], s["base"][i], s["head"][i]


def camera_curves(rows):
    ts = np.array([r["t"] for r in rows])
    cur = {k: pchip(ts, np.array([r[k] for r in rows], float)) for k in ("az", "el", "shift", "lead", "dz", "gain")}
    cur["off"] = [pchip(ts, np.array([r["off"][k] for r in rows], float)) for k in range(3)]
    cur["dist"] = pchip(ts, np.log([r["dist"] for r in rows]))
    cur["lens"] = pchip(ts, np.log([r["lens"] for r in rows]))
    # follow weight: 1 on follow rows
    cur["w"] = pchip(ts, np.array([1.0 if r["tgt"] is None else 0.0 for r in rows]))
    # fixed target: follow rows take the real followed position at their time (continuous when the weight goes to 0)
    fixed = []
    for r in rows:
        if r["tgt"] is not None:
            fixed.append(np.array(r["tgt"], float))
        else:
            aim, _b, head = follow_at(int(round(r["t"] * FPS)))
            fixed.append(aim + head * r["lead"] + np.array([0, 0, r["dz"]]) + np.array(r["off"], float))
    fixed = np.array(fixed)
    cur["fixed"] = [pchip(ts, fixed[:, k]) for k in range(3)]
    # follow rows that carry no cherenkov value keep the previous one
    ch, last = [], 0.32
    for r in rows:
        last = r["cher"] if r["cher"] is not None else last
        ch.append(last)
    cur["cher"] = pchip(ts, np.array(ch))
    cur["rk"] = pchip(ts, np.array([r["rk"] for r in rows], float))
    return cur


CUR_A = camera_curves([r for r in ROWS if r["t"] < CUT_T])
CUR_B = camera_curves([r for r in ROWS if r["t"] >= CUT_T])


def cur_at(t):
    """Camera curves in force at video time t (one hard cut at CUT_T)."""
    return CUR_B if t >= CUT_T - 1e-6 else CUR_A



ADJUST = {}


def load_adjust():
    global ADJUST
    if "--no-adjust" not in sys.argv:
        for nm in ("cam_adjust.json", "cam_adjust_m1.json", "cam_adjust_m2.json", "cam_adjust_m3.json"):
            path = os.path.join(ROOT, "out", "video", nm)
            if os.path.exists(path):
                ADJUST.update({int(k): v for k, v in json.load(open(path)).items()})
    if ADJUST:
        # smooth the offsets of consecutive frames (the optimizer already limits the step, this removes the stairs)
        ks = sorted(ADJUST)
        if ks:
            arr = np.array([ADJUST[k] for k in ks], float)
            arr[:, 2] = np.log(arr[:, 2])
            out = {}
            run = [0]
            for i in range(1, len(ks) + 1):
                if i == len(ks) or ks[i] != ks[i - 1] + 1:
                    seg = arr[run[0]:i]
                    sm = gsmooth(seg, 0.12 * FPS) if len(seg) > 3 else seg
                    for j, k in enumerate(ks[run[0]:i]):
                        out[k] = [sm[j, 0], sm[j, 1], math.exp(sm[j, 2])]
                    run = [i]
            ADJUST = out


def camera_pose(f):
    t = f / FPS
    c = cur_at(t)
    az, el, dist = float(c["az"](t)), float(c["el"](t)), float(math.exp(c["dist"](t)))
    lens, shift = float(math.exp(c["lens"](t))), float(c["shift"](t))
    w = float(np.clip(c["w"](t), 0.0, 1.0))
    X = np.array([float(g(t)) for g in c["fixed"]])
    aim, base, head = follow_at(f)
    lead_cap = 0.22 * dist * (SENSOR_H / 2.0) / lens * ASPECT      # the molecule stays in the central third whatever the keyed lead
    off = head * min(float(c["lead"](t)), lead_cap) + np.array([0, 0, float(c["dz"](t))]) + np.array([float(g(t)) for g in c["off"]])
    on = float(np.linalg.norm(off))
    if on > 2.0 * lead_cap:        # keyed offsets (generator look) never push the molecule out of the frame
        off = off * (2.0 * lead_cap / on)
    tgt = w * (aim + off) + (1 - w) * X
    pos_t = w * (base + off) + (1 - w) * X
    a = ADJUST.get(f)
    az_eff, el_eff, dist_eff = az, el, dist
    if a is not None:   # optimizer offsets (azimuth deg, elevation deg, distance scale), weighted by the follow weight
        az_eff, el_eff, dist_eff = az + a[0] * w, min(max(el + a[1] * w, -5.0), 80.0), dist * (1 + (a[2] - 1) * w)
    pos = pos_t + sph(az_eff, el_eff) * dist_eff
    return pos, tgt, lens, shift, dist, dict(az=az, el=el, dist=dist, pos_t=pos_t)


def project(pos, tgt, lens, shift, p):
    """NDC (x right, y up, frame = [-1, 1]) and depth of a world point for the animate.py camera (look at, sensor fit vertical)."""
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
    return float(d @ r) / dep / (tv * ASPECT), float(d @ u) / dep / tv - 2 * shift, dep


# ---------------------------------------------------------------------------
# Texts (French, from the outputs)
# ---------------------------------------------------------------------------
def numbers():
    fuel = json.load(open(os.path.join(ROOT, "out", "fuel1d.json")))
    loop = json.load(open(os.path.join(ROOT, "data", "primary", "loop1d.json")))
    sec = json.load(open(os.path.join(ROOT, "out", "secondary1d.json")))
    ter = json.load(open(os.path.join(ROOT, "out", "tertiary1d.json")))
    hl, sh = fuel["headline"], sec["headline"]
    m1 = TR["m1"]
    core = next(s for s in m1.segments if s["name"] == "core")
    t_core_exit = m1.temp_at(core["t_exit_s"])
    pc = sec["cycle"]["state_points"]
    return dict(
        centre=hl["pellet_centerline_avg_c"], gaine=hl["clad_outer_avg_c"], t_hot=t_core_exit,
        p_primary=m1.p_at(0.5) / 1e5, t_sat=pc["sg_outlet"]["t_c"], v_steam=sh["main_steam_velocity_ms"],
        t_hp=sh["hp_turbine_transit_ms"] / 1000.0, p_cond=pc["lp_exhaust"]["p_pa"] / 1e5, gross=sh["gross_power_mw"],
        t_pipe=ter["headline"]["cw_return_pipe_time_s"] / 60.0, evap=ter["headline"]["evaporation_percent"],
        T1=loop["loop_time_s"], T2=sh["secondary_loop_time_min"], T3=ter["headline"]["liquid_loop_time_min"],
        heat_in=sh["nsss_thermal_power_mw"], heat_out=sh["gross_power_mw"])


NUM = numbers()
TITLE = "The journey of water through a nuclear power plant"
SUBTITLE = "Wolf Creek plant (Kansas) and its twin Callaway · public NRC data"
HONESTY = "Site layout reconstructed · tower: Callaway, twin of Wolf Creek · 1D models and OpenFOAM CFD"
CAPTIONS = [  # (key, text, t0, t1, size): sequential, one at a time, each at least 2.2 s
    ("title", TITLE, 0.3, 3.0, 52),
    ("subtitle", SUBTITLE, 3.2, 6.6, 36),
    ("fuel1", "The fuel: uranium oxide pellets, in 51,000 rods", 19.4, 22.2, 40),
    ("fuel2", "A neutron splits a uranium-235 nucleus: the two fragments slow down in the pellet and heat it", 22.4, 25.6, 33),
    ("fuel3", f"{fr_int(NUM['centre'])}{NB}°C at the center of the pellet, {fr_int(NUM['gaine'])}{NB}°C at the surface of the rod", 25.8, 28.0, 40),
    ("p1", "Primary circuit: 155" + NB + "bar, the water never boils", 28.6, 31.4, 40),
    ("p2", f"{fr_int(NUM['t_hot'])}{NB}°C at the core outlet", 32.6, 35.0, 40),
    ("relay1", "The heat crosses the tube wall. The water stays on its side.", 44.9, 48.2, 40),
    ("s1", f"Secondary circuit: the water boils at {fr_int(NUM['t_sat'])}{NB}°C", 51.0, 53.6, 40),
    ("s2", f"{fr_int(NUM['v_steam'])}{NB}m/s toward the turbine hall", 56.4, 58.8, 40),
    ("s3", f"High-pressure turbine: crossed in {fr_num(NUM['t_hp'], 3)}{NB}s", 59.6, 62.4, 40),
    ("s4", "Dried, then reheated", 63.7, 66.0, 40),
    ("s5", f"Expanded down to vacuum: {fr_num(NUM['p_cond'], 3)}{NB}bar", 66.3, 68.6, 40),
    ("s6", f"{fr_int(NUM['gross'])}{NB}MW of electricity", 68.7, 70.9, 40),
    ("relay2", "It turns back into water on a cold tube, and heats the water inside it.", 71.8, 74.8, 40),
    ("k1", f"{fr_num(NUM['t_pipe'])}{NB}min of piping to the tower", 78.1, 80.5, 40),
    ("k2", f"{fr_num(NUM['evap'])}% of the water evaporates, this molecule with it", 84.8, 87.3, 40),
    ("k3", "The warm air rises by itself: no fans, just natural draft", 87.5, 90.0, 36),
    ("k4", "The white plume is this vapor turning back into droplets. Not smoke.", 90.2, 93.4, 36),
]
LABELS = [  # circuit labels of the reveal: key, text, t0, t1, world anchor (base of the unit), radius m
    ("primary", "Primary circuit", 8.3, 10.5, (22.0, -14.0, G0), 22.0),
    ("secondary", "Secondary circuit", 10.7, 12.9, (115.0, -24.0, G0), 25.0),
    ("tertiary", "Cooling circuit", 13.1, 15.3, (330.0, 120.0, G0), 45.0),
]
END_T0 = 93.9
END = [f"One loop: primary {fr_num(NUM['T1'], 0)}{NB}s · secondary {fr_num(NUM['T2'])}{NB}min · cooling {fr_num(NUM['T3'], 0)}{NB}min",
       "Out of 3 units of heat, " + str(max(1, round(3 * NUM["heat_out"] / NUM["heat_in"]))) + " becomes electricity"]
FISSION = (22.5, 25.6)         # schematic window (video s)
HUD_NAMES = {"m1": "Primary circuit", "m2": "Secondary circuit", "m3": "Cooling circuit"}
PLACE_EN = {  # on-screen texts are in English: segment labels of the molecules file, translated
    "cœur": "core", "plénum supérieur": "upper plenum", "tubulure de sortie": "outlet nozzle", "branche chaude": "hot leg",
    "boîte à eau d'entrée": "steam generator inlet plenum", "tubes en U": "U-tubes", "faisceau tubulaire": "tube bundle",
    "séparateurs": "moisture separators", "sécheurs": "steam dryers", "sortie vapeur": "steam outlet",
    "ligne vapeur principale": "main steam line", "vannes d'admission": "turbine inlet valves",
    "turbine haute pression": "high-pressure turbine", "vers les sécheurs-surchauffeurs": "to the moisture separator reheaters",
    "sécheur-surchauffeur": "moisture separator reheater", "vers les turbines basse pression": "to the low-pressure turbines",
    "turbine basse pression": "low-pressure turbine", "condenseur": "condenser", "tube du condenseur": "condenser tube",
    "boîte à eau de sortie": "outlet water box", "conduite vers la tour": "pipe to the tower", "colonne montante": "riser",
    "distribution d'eau chaude": "hot water distribution", "pulvérisation": "spray nozzles", "corps d'échange": "fill",
    "montée dans la tour": "rising through the tower", "panache": "plume"}
PLACE = {  # label shown for each segment of each molecule (English, see PLACE_EN)
    k: {i: PLACE_EN.get(s["label_fr"], s["label_fr"]) for i, s in enumerate(v.segments)} for k, v in TR.items()}
KEY_STILLS = {   # name -> video seconds: the key moments rendered as stills before the full render
    "street": 1.6, "reveal": 11.4, "fuel": 20.8, "fission": 24.2, "m1_hot_leg": 36.1, "relay1": 46.6, "separator": 54.0,
    "hp_turbine": 60.8, "after_cut": 71.1, "relay2": 73.7, "fill_evaporation": 85.6, "plume": 91.6, "end_card": 98.0}
ROLL_MAX = 90.0                 # camera roll (deg) of the fission shot: the rod runs horizontally between the caption and the schematic
GROUND_FADE_IN, GROUND_FADE_OUT = (75.8, 76.6), (80.8, 81.6)   # ground slabs ghosted over the buried pipe
FILL_FADE_IN, FILL_FADE_OUT = (83.5, 84.1), (86.0, 86.5)
RELAY1 = (45.9, 47.4)          # heat pulse through the tube wall
RELAY2 = (72.9, 74.5)          # steam droplet on the cold tube, pulse into the tube water
M2_BIRTH = (47.4, 47.9)        # bubble grows
M3_BIRTH = (74.5, 74.9)


# ---------------------------------------------------------------------------
# Rotor speed: 1800 rpm at the clock of m2 where the turbines are on screen (HP, LP), a slow visual rate elsewhere
# ---------------------------------------------------------------------------
RPM_HZ = 30.0


def rotor_rate(t):
    """Slow-down factor of the rotor clock (video s per rotor s) at video time t."""
    if 59.0 <= t <= 69.6:
        return max(rate_of_video("m2", t), 24.0)
    return 60.0


def rotor_angles():
    t = np.arange(N_FRAMES) / FPS
    om = np.array([2 * math.pi * RPM_HZ / rotor_rate(x) for x in t])
    return np.concatenate([[0.0], np.cumsum(om[:-1] / FPS)])


ROT = rotor_angles()


# ---------------------------------------------------------------------------
# Clock factor text (hysteresis so that it does not flicker)
# ---------------------------------------------------------------------------
NICE = [2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000]


def nice(x):
    return min(NICE, key=lambda v: abs(math.log(v / x)))


def hud_frames(owner):
    """Per-frame clock factor shown in the HUD: ('slow motion', n) / ('sped up', n) / None, with hold."""
    out, last = [], None
    for f in range(N_FRAMES):
        t = f / FPS
        name = owner[f]
        if name is None:
            out.append(None)
            last = None
            continue
        r = rate_of_video(name, t)
        want = None
        if r >= 1.8:
            want = ("slow motion", nice(r))
        elif r <= 0.55:
            want = ("sped up", nice(1.0 / r))
        if want is None or last is None or want[0] != last[0] or abs(math.log(want[1] / last[1])) > 0.45:
            last = want
        out.append(last if want is not None else None)
    return out


def hud_owner(f):
    t = f / FPS
    if 28.0 <= t < 47.45:
        return "m1"
    if 47.45 <= t < 74.55:
        return "m2"
    if 74.55 <= t < 93.5:
        return "m3"
    return None


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def mol_window(name, t):
    for n, a, b, fade in MOL_WINDOWS:
        if n == name:
            return min(ramp(t, a, a + fade), 1.0 - ramp(t, b - fade, b))
    return 0.0


def mol_states(t):
    """Per slot: molecule name, simulated time in its own clock, visibility 0..1, ramp of the birth bubble."""
    out = []
    for name, a, b, _fade in MOL_WINDOWS:
        s = sim_of_video(name, t)
        vis = mol_window(name, t)
        if vis > 0:
            birth = {"m2": M2_BIRTH, "m3": M3_BIRTH}.get(name)
            d = dict(id=name, sim=round(s, 5), vis=round(vis, 4), born=round(ramp(t, *birth), 4) if birth else 1.0)
            if name == "m2":
                d["drop"] = round(ramp(t, 72.3, 73.0), 4)     # the vapor bubble contracts to a droplet on the cold tube
            out.append(d)
    if t >= LAP_T0 - 0.5:   # end overview: one new molecule per circuit, laps at a fixed clock
        u = max(t - LAP_T0, 0.0) / (T_TOTAL - LAP_T0)
        fade = ramp(t, LAP_T0 - 0.5, LAP_T0 + 0.3)
        for name in ("m1", "m2", "m3"):
            if name == "m3":
                lo = 0.0
                s = lo + 255.0 * u + 0.0
            else:
                s = TR[name].t_end * u
            # replace the finished follow molecule (same id) by the lap molecule
            out = [o for o in out if o["id"] != name]
            out.append(dict(id=name, sim=round(s, 5), vis=round(fade, 4), born=1.0, lap=1))
    return out


def anchors_at(f, cam):
    t = f / FPS
    pos, tgt, lens, shift, _d, _x = cam
    out = {}
    for key, _txt, t0, t1, pt, rad in LABELS:
        if t0 - 0.1 <= t <= t1 + 0.1:
            pr = project(pos, tgt, lens, shift, pt)
            if pr is not None:
                tv = (SENSOR_H / 2.0) / lens
                out[key] = [round((pr[0] * 0.5 + 0.5) * W, 1), round((0.5 - pr[1] * 0.5) * H, 1), round(rad / pr[2] / tv * (H / 2.0), 1)]
    return out


def module_gain(t, mod):
    a, b = LIGHT_UP[mod]
    return ramp(t, a, b)


def plan():
    frames = []
    owners = [hud_owner(f) for f in range(N_FRAMES)]
    clock = hud_frames(owners)
    for f in range(N_FRAMES):
        t = f / FPS
        cam = camera_pose(f)
        pos, tgt, lens, shift, dist, extra = cam
        prof = profile_at(t)
        look = float(pchip([k[0] for k in LOOK_KEYS], [k[1] for k in LOOK_KEYS])(t))
        rig_on = 1.0 if t >= REVEAL["nuclear"][0] + 1.0 else 0.0
        gains = {m: module_gain(t, m) for m in LIGHT_UP}
        if t >= LINK_ALL_AT:
            gains = {m: 1.0 for m in LIGHT_UP}
        rk = float(cur_at(t)["rk"](t))
        rig_scale = max(dist * rk, 0.008)
        if t < 14.8:
            rig_scale = 60.0
        gain = float(cur_at(t)["gain"](t))
        if t < 14.8:
            gain = 1.6
        reveal = {m: round(ramp(t, *REVEAL[m]), 4) for m in REVEAL}
        rec = dict(
            t=round(t, 4), cam=[round(float(x), 5) for x in pos], tgt=[round(float(x), 5) for x in tgt],
            lens=round(lens, 3), shift=round(shift, 4), dist=round(float((pos - tgt) @ (pos - tgt)) ** 0.5, 4), prof=prof, look=round(look, 4),
            az=round(extra['az'], 3), el=round(extra['el'], 3), kdist=round(extra['dist'], 4), pos_t=[round(float(x), 5) for x in extra['pos_t']],
            rig=dict(on=rig_on, scale=round(rig_scale, 5), gain=round(gain, 3), mods=[round(gains[m], 4) for m in ("nuclear", "turbine", "site")],
                     linked_all=1 if t >= LINK_ALL_AT else 0),
            cher=round(float(cur_at(t)["cher"](t)), 4), rt=0 if prof in RT_OFF else 1, reveal=reveal,
            gfade=round(min(ramp(t, *GROUND_FADE_IN), 1.0 - ramp(t, *GROUND_FADE_OUT)), 4),
            roll=round(ROLL_MAX * min(ramp(t, 21.0, 22.4), 1.0 - ramp(t, 26.2, 27.8)), 3),
            exposure=round(max(0.7 * (1.0 - ramp(t, 4.0, 7.0)), 1.1 * min(ramp(t, 83.4, 84.2), 1.0 - ramp(t, 86.2, 87.0))), 3),
            samples=40 if 83.4 <= t <= 86.8 else 0,
            ffade=round(min(ramp(t, *FILL_FADE_IN), 1.0 - ramp(t, *FILL_FADE_OUT)), 4),
            mols=mol_states(t), rotor=round(float(ROT[f]), 5), drift=round(0.04 * t, 4),
            shadows=120.0 if (t < 4.6) else 0.0,
        )
        # relay pulses
        pulse = None
        for (a, b, src, dst) in ((RELAY1[0], RELAY1[1], ("m1", TR["m1"].events["handoff_1"]), ("m2", 0.0)),
                                 (RELAY2[0], RELAY2[1], ("m2", TR["m2"].events["handoff_2"]), ("m3", 0.0))):
            if a <= t <= b:
                pulse = dict(src=src[0], src_sim=src[1], dst=dst[0], dst_sim=dst[1], u=round((t - a) / (b - a), 4))
        rec["pulse"] = pulse
        # HUD
        owner = owners[f]
        if owner is not None:
            tr = TR[owner]
            s = sim_of_video(owner, t)
            cf = clock[f]
            rec["hud"] = dict(circuit=HUD_NAMES[owner], place=PLACE[owner].get(tr.seg_at(s), ""), sim=round(s, 4),
                              temp=round(tr.temp_at(s), 1), p=round(tr.p_at(s) / 1e5, 4), clock=list(cf) if cf else None,
                              dec=3 if owner == "m2" and 59.0 <= t <= 69.6 else 1)
        else:
            rec["hud"] = None
        rec["anchors"] = anchors_at(f, cam)
        rec["fission"] = round((t - FISSION[0]) / (FISSION[1] - FISSION[0]), 4) if FISSION[0] - 0.3 <= t <= FISSION[1] + 0.3 else -1.0
        frames.append(rec)
    meta = dict(fps=FPS, n=N_FRAMES, width=W, height=H, t_total=T_TOTAL, captions=CAPTIONS, labels=[dict(key=k, text=x, t0=a, t1=b) for k, x, a, b, _p, _r in LABELS],
                end_t0=END_T0, end=END, honesty=HONESTY, fission=list(FISSION), numbers=NUM, clock_pts=CLOCK_PTS, follow=FOLLOW_RANGES,
                mol_windows=MOL_WINDOWS, key_stills=KEY_STILLS, cut_t=CUT_T, relay1=list(RELAY1), relay2=list(RELAY2))
    return dict(meta=meta, frames=frames)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check(pl):
    fr = pl["frames"]
    print("numbers:", {k: round(v, 3) if isinstance(v, float) else v for k, v in NUM.items()})
    for t0, t1, name in FOLLOW_RANGES:
        a, b = int(round(t0 * FPS)), int(round(t1 * FPS))
        n = out = off = 0
        for f in range(a, min(b, len(fr) - 1) + 1):
            ms = [m for m in fr[f]["mols"] if m["id"] == name and not m.get("lap")]
            if not ms or ms[0]["vis"] < 0.5:
                continue
            m = ms[0]
            p = TR[name].pos(m["sim"])
            pr = project(fr[f]["cam"], fr[f]["tgt"], fr[f]["lens"], fr[f]["shift"], p)
            n += 1
            if pr is None or abs(pr[0]) > 0.92 or abs(pr[1]) > 0.94:
                out += 1
            elif abs(pr[0]) > 1 / 3 or abs(pr[1]) > 1 / 3 + 0.17:
                off += 1
        print(f"follow {name}: {n} frames with the molecule shown, outside the frame {out} ({100 * out / max(n, 1):.1f} %), outside the central third {off}")
    cam = np.array([x["cam"] for x in fr])
    sp = np.linalg.norm(np.diff(cam, axis=0), axis=1) * FPS
    print(f"camera speed max {sp.max():.1f} m/s at t={sp.argmax() / FPS:.2f}")
    for name in ("m1", "m2", "m3"):
        a, b = _CLK_RANGE[name]
        rs = [rate_of_video(name, a + (b - a) * i / 200) for i in range(201)]
        print(f"clock {name}: video {a:.1f} to {b:.1f} s, rate min {min(rs):.3f} max {max(rs):.1f}")


def main():
    load_adjust()
    pl = plan()
    out = os.path.join(ROOT, "out", "video")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "plan.json"), "w") as fh:
        json.dump(pl, fh, separators=(",", ":"), ensure_ascii=False)
    if "--quiet" not in sys.argv:
        check(pl)
    print("wrote", os.path.join(out, "plan.json"))


if __name__ == "__main__":
    main()
