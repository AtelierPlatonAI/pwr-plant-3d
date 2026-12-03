"""Film v3: flow model of the molecule crowd (spec/story_plant_v3.md R1, R2, R3, R5). Pure numpy, no bpy.

Shared by film_fx.py (drawing, inside Blender) and by video_checks.py (checks outside Blender), so that what is measured is what is drawn.

Conventions
- Every crowd molecule is a particle of the SAME flow as the hero: on a track it follows the hero's own trajectory with a time offset
  (so it moves at the local 1D speed, whatever the segment) and a speed spread of +-10 %; in the hand-built scenes it moves along the
  flow axis at the scene speed times (1 + eps_i).
- Agitation (heat): smooth band-limited jiggle = sum of 3 sines with random phases. The phase is the integral of the frequency, so a change of
  temperature never makes a phase jump (no flicker at 30 fps). amplitude 0.06 + 0.34 a hero diameters, frequency 1 + 3 a Hz on screen,
  tumble speed x (1 + 2 a).
"""
import math

import numpy as np

# The hand-built close-ups (subchannel, relays, boiling, condenser tubes, fill film) have their own constant world size (film_scenes.py).
# Extent radius of the ball and stick H2O in oxygen radii (O at 0.79 below the centroid, H at 1.59 with radius 0.6).
H2O_EXT = 2.19
SPREAD = 0.10                 # speed spread of the crowd around the local flow speed
JIG_RATIOS = np.array([1.0, 1.37, 1.83])
JIG_WEIGHTS = np.array([0.55, 0.30, 0.15])

# World size of the molecule (oxygen radius, m) per zone: fixed, from the local inner diameter of the pipe or the size of the equipment
# (about 0.18 x inner radius in pipes: 9 % of the diameter, the H2O extent is then 40 % of the radius). Smoothed in time by video_plan.
ZONE_R = {
    "m1": {"core": 0.09, "upper_plenum": 0.09, "outlet_nozzle": 0.067, "hot_leg": 0.067, "sg_inlet_plenum": 0.08, "sg_tubes": 0.04},
    "m2": {"sg_bundle": 0.12, "sg_separators": 0.12, "sg_dryers": 0.12, "sg_steam_outlet": 0.09, "main_steam_line": 0.07, "steam_valves": 0.07,
           "hp_turbine": 0.10, "crossunder": 0.126, "msr": 0.14, "crossover": 0.20, "lp_turbine": 0.20, "condenser_shell": 0.25},
    "m3": {"condenser_tube": 0.18, "cw_outlet_box": 0.18, "cw_return_pipe": 0.18, "tower_riser": 0.16, "tower_distribution": 0.126,
           "tower_spray": 0.126, "tower_fill": 1.2, "tower_air": 1.2, "plume": 1.2},
}
# Inner radius (m) of the fluid volume per segment (0 where the segment is an equipment without a crowd volume)
ZONE_RAD = {
    "m1": {"core": 0.0, "upper_plenum": 0.0, "outlet_nozzle": 0.37, "hot_leg": 0.37, "sg_inlet_plenum": 0.0, "sg_tubes": 0.0},
    "m2": {"sg_bundle": 1.3, "sg_separators": 1.2, "sg_dryers": 1.2, "sg_steam_outlet": 0.5, "main_steam_line": 0.38, "steam_valves": 0.38,
           "hp_turbine": 0.0, "crossunder": 0.7, "msr": 0.0, "crossover": 1.1, "lp_turbine": 0.0, "condenser_shell": 1.6},
    "m3": {"condenser_tube": 0.0, "cw_outlet_box": 1.0, "cw_return_pipe": 1.0, "tower_riser": 0.9, "tower_distribution": 0.7, "tower_spray": 0.0,
           "tower_fill": 0.0, "tower_air": 0.0, "plume": 0.0},
}


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------
# Agitation
# ---------------------------------------------------------------------------
def agit_level(temp_c, lo, hi):
    return float(np.clip((temp_c - lo) / (hi - lo), 0.0, 1.0))


def agit_amp(a):
    """Peak amplitude of the jiggle in molecule diameters."""
    return 0.06 + 0.34 * np.asarray(a, float)


def agit_freq(a):
    """Screen frequency (Hz)."""
    return 1.0 + 3.0 * np.asarray(a, float)


def agit_tumble(a):
    return 1.0 + 2.0 * np.asarray(a, float)


def agit_tables(a_series, fps=30.0):
    """From a(t) per frame: (a, phase of the jiggle (rad), phase of the tumble (1 = one nominal turn unit)) integrated over the frames."""
    a = np.asarray(a_series, float)
    dt = 1.0 / fps
    ph = np.concatenate([[0.0], np.cumsum(2.0 * math.pi * agit_freq(a[:-1]) * dt)])
    pt = np.concatenate([[0.0], np.cumsum(agit_tumble(a[:-1]) * dt)])
    return a, ph, pt


def jiggle(jph, ph, amp_m):
    """Offsets (n, 3) in m. jph (n, 3, 3) random phases, ph the jiggle phase (rad, scalar or (n,)), amp_m peak amplitude in m (scalar or (n,))."""
    ph = np.asarray(ph, float)
    ph = ph[..., None, None] if ph.ndim else ph
    s = np.sin(ph * JIG_RATIOS[None, None, :] + jph)                 # (n, 3 axes, 3 sines)
    off = (s * JIG_WEIGHTS[None, None, :]).sum(axis=2)
    return off * np.asarray(amp_m, float).reshape(-1, 1) if np.ndim(amp_m) else off * float(amp_m)


class Particles:
    """Persistent random parameters of a crowd (the same for every frame, so that any frame range can be rendered)."""

    def __init__(self, n_max, seed=3):
        rng = np.random.default_rng(seed)
        k = np.arange(1, n_max + 1)
        self.n_max = n_max
        self.u0 = ((k * 0.6180339887) % 1.0) * 2.0 - 1.0              # position along the window, -1..1
        self.rho = (k * 0.7548776662) % 1.0                           # radial position (sqrt law gives an even spread over the disc)
        self.phi = ((k * 0.5698402910) % 1.0 - 0.5) * math.pi         # half disc facing away from the camera
        self.eps = rng.uniform(-SPREAD, SPREAD, n_max)
        self.wph = rng.uniform(0, 2 * math.pi, (n_max, 2))            # lateral wander phases
        self.wfq = rng.uniform(0.15, 0.35, (n_max, 2))                # Hz
        self.jph = rng.uniform(0, 2 * math.pi, (n_max, 3, 3))
        self.axes = rng.normal(size=(n_max, 3))
        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)
        self.ang0 = rng.uniform(0, 2 * np.pi, n_max)
        self.spin = rng.uniform(0.4, 1.4, n_max)
        self.size = rng.uniform(0.92, 1.08, n_max)


def wander(par, idx, t):
    """Slow lateral wander (phi shift in rad, radial factor 0.85..1.15), a function of time only."""
    dphi = 0.35 * np.sin(2 * math.pi * par.wfq[idx, 0] * t + par.wph[idx, 0])
    rf = 1.0 + 0.15 * np.sin(2 * math.pi * par.wfq[idx, 1] * t + par.wph[idx, 1])
    return dphi, rf


# ---------------------------------------------------------------------------
# Crowd on a molecule track
# ---------------------------------------------------------------------------
def interp_xyz(track, tau):
    return np.stack([np.interp(tau, track.t, track.xyz[:, k]) for k in range(3)], axis=1)


def track_crowd(par, n, track, sim, sref, w_tau, rad_fn, R_h, cam, hero_pos, a_mean, ph_jig, t_video, crowd_scale=0.8, half_disc=True):
    """World positions of the crowd of a track follow. Returns a dict with the molecule centres P (with jiggle), the axis points C, the
    arclength s, the inner radius rl, the centre offset from the axis, the molecule radius, and the indices kept.
    Everything is a function of (sim, t_video): a frame never depends on another one."""
    idx = np.arange(n)
    R_c = crowd_scale * R_h
    delta = (par.u0[idx] * w_tau + par.eps[idx] * (sim - sref) + w_tau) % (2.0 * w_tau) - w_tau
    tau = np.clip(sim + delta, 0.0, track.t_end)
    C = interp_xyz(track, tau)
    d = max(1e-3, 0.004 * w_tau)
    tg = interp_xyz(track, np.clip(tau + d, 0.0, track.t_end)) - interp_xyz(track, np.clip(tau - d, 0.0, track.t_end))
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    s = np.interp(tau, track.t, track.s)
    v = np.asarray(hero_pos, float) - np.asarray(cam, float)
    v /= np.linalg.norm(v)
    e1 = v[None, :] - (tg @ v)[:, None] * tg                          # view direction projected on the cross-section (pointing away from the camera)
    nrm = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = np.where(nrm > 1e-4, e1 / np.maximum(nrm, 1e-9), np.cross(tg, [0, 0, 1.0]))
    e2 = np.cross(tg, e1)
    rl = rad_fn(s)
    amp = float(agit_amp(a_mean)) * 2.0 * R_c
    margin = H2O_EXT * R_c * 1.03 + amp
    r_max = np.maximum(0.93 * rl - margin, 0.0)
    dphi, rf = wander(par, idx, t_video)
    phi = par.phi[idx] * (1.0 if half_disc else 2.0) + dphi
    r = r_max * np.sqrt(par.rho[idx]) * np.clip(rf, 0.0, 1.0 / 0.93 * 0.93)
    r = np.minimum(r, r_max)
    off = r[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    jg = jiggle(par.jph[idx], ph_jig, amp)
    # the jiggle may move the molecule, but never beyond the margin that was reserved for it
    P = C + off + jg
    ok = r_max > 0.0
    return dict(idx=idx, P=P, C=C, s=s, rl=rl, off=off, R_c=R_c, ok=ok, tau=tau, jig=jg, tg=tg, margin=margin)


def clear_line(P, cam, target, radius):
    """Mask of the points that do NOT hide target from the camera."""
    cam, target = np.asarray(cam, float), np.asarray(target, float)
    v = target - cam
    L = np.linalg.norm(v)
    u = v / L
    w = P - cam
    t = w @ u
    perp = np.linalg.norm(w - t[:, None] * u, axis=1)
    return ~((t < L + radius * 1.2) & (perp < radius))
