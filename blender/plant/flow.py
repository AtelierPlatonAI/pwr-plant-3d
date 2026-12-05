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
    "m3": {"condenser_tube": 0.18, "cw_outlet_box": 0.18, "cw_return_pipe": 0.18, "tower_riser": 0.16, "tower_distribution": 0.045,
           "tower_spray": 0.045, "tower_fill": 0.045, "tower_fill_exit": 0.045, "tower_air": 1.2, "plume": 1.2},
}
# Inner radius (m) of the fluid volume per segment (0 where the segment is an equipment without a crowd volume)
ZONE_RAD = {
    "m1": {"core": 0.0, "upper_plenum": 0.0, "outlet_nozzle": 0.37, "hot_leg": 0.37, "sg_inlet_plenum": 0.9, "sg_tubes": 0.12},      # v4 (spec 8b): the crowd follows the hero into the plenum and the U-tube (the tube is drawn as a symbolic 12 cm stream: the real 15 mm tube is thinner than the hero)
    "m2": {"sg_bundle": 1.3, "sg_separators": 2.1, "sg_dryers": 2.1, "sg_steam_outlet": 0.35, "main_steam_line": 0.317, "steam_valves": 0.317,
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


# Fill close-up (molecules large on screen): Thomas found the jiggle too strong there (2026-12-04), so it is calmed
FILL_CALM_AMP = 0.3
FILL_CALM_FREQ = 0.4


def calm_ag(ag, k_amp, k_freq):
    """Agitation (a, jiggle phase, tumble phase) with the jiggle amplitude scaled by k_amp and the jiggle and tumble speeds by k_freq.
    The amplitude scale is folded into an equivalent level a, so that every user of agit_amp(a) gets it."""
    a, ph, pt = ag
    a_eff = (k_amp * float(agit_amp(a)) - 0.06) / 0.34
    return [a_eff, ph * k_freq, pt * k_freq]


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
    dphi = 0.06 * np.sin(2 * math.pi * par.wfq[idx, 0] * t + par.wph[idx, 0])
    rf = 1.0 + 0.04 * np.sin(2 * math.pi * par.wfq[idx, 1] * t + par.wph[idx, 1])
    return dphi, rf


# ---------------------------------------------------------------------------
# Crowd on a molecule track
# ---------------------------------------------------------------------------
def interp_xyz(track, tau):
    return np.stack([np.interp(tau, track.t, track.xyz[:, k]) for k in range(3)], axis=1)


_STRAIGHT = {}


def sg_straight(track):
    """Film v4 (spec 6): the hero's own track in the steam generator is a 4-turn helix in its separator, then a zigzag in the dryers. The crowd must not replay it
    (one twisted rope from the deck to the nozzle): over the separators and the dryers its axis is the vertical line of the shell axis, blended in and out over a
    short length of the track, and (fix round) it spreads over the whole width of the shell there (see track_crowd). Returns a function (C, tg, s) -> (C, tg, w),
    w = weight 0..1 of the separator and dryer zone, or None for a track without separators."""
    names = [sg["name"] for sg in track.segments]
    if "sg_separators" not in names:
        return None
    key = id(track)
    if key not in _STRAIGHT:
        i0, i1 = names.index("sg_separators"), names.index("sg_dryers")
        cxy = np.array(SG_AXIS_XY, float)                     # the vertical axis of the shell (the hero's helix is off axis, in one separator), moved a little toward the side of the hero
        s_a = float(track.s_at(track.segments[i0]["t_enter_s"]))
        s_b = float(track.s_at(track.segments[i1]["t_exit_s"]))

        def fix(C, tg, s):
            w = smoothstep((s - s_a) / 0.8) * (1.0 - smoothstep((s - (s_b - 0.4)) / 0.6))
            C2 = C.copy()
            C2[:, :2] = C[:, :2] * (1.0 - w)[:, None] + cxy[None, :] * w[:, None]
            t2 = tg * (1.0 - w)[:, None] + np.array([0.0, 0.0, 1.0])[None, :] * w[:, None]
            return C2, t2 / np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-12), w
        _STRAIGHT[key] = fix
    return _STRAIGHT[key]


SG_ELL = np.array([math.cos(math.radians(45.0)), math.sin(math.radians(45.0)), 0.0])     # along the divider plate (build_loop.ELL), normal of the cut plane, pointing to the remaining half
SG_NRM = np.array([-SG_ELL[1], SG_ELL[0], 0.0])
SG_AXIS_XY = (11.01, 0.0)          # data/geometry.json steam_generator.axis_x = 11.01, axis_y = 0 (the crowd is centred on the shell axis, in the plane of the cut)


def cut_side(tg):
    """Unit vectors u (n, 3) pointing to the REMOVED half of loop 1 of the main steam line (lib3d.cut_frames with face_h = -ELL): horizontal runs lose the top half
    (u = +z), vertical runs the half facing the camera (u = -ELL), blended by |tangent z| from 0.80 to 0.95."""
    zz = np.array([0.0, 0.0, 1.0])
    hh = -SG_ELL
    u1 = zz[None, :] - tg * (tg @ zz)[:, None]
    u2 = hh[None, :] - tg * (tg @ hh)[:, None]
    n1 = np.linalg.norm(u1, axis=1, keepdims=True)
    n2 = np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-9)
    wv = np.clip((np.abs(tg[:, 2]) - 0.80) / 0.15, 0.0, 1.0)
    wv = wv * wv * (3.0 - 2.0 * wv)
    wv = np.where(n1[:, 0] < 1e-6, 1.0, wv)
    u = u1 / np.maximum(n1, 1e-9) * (1.0 - wv)[:, None] + u2 / n2 * wv[:, None]
    u = u - tg * np.sum(u * tg, axis=1, keepdims=True)
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)


def track_crowd(par, n, track, sim, sref, w_tau, rad_fn, R_h, cam, hero_pos, a_mean, ph_jig, t_video, crowd_scale=0.8, half_disc=True, win=None, straight=None):
    """World positions of the crowd of a track follow. Returns a dict with the molecule centres P (with jiggle), the axis points C, the
    arclength s, the inner radius rl, the centre offset from the axis, the molecule radius, and the indices kept.
    Everything is a function of (sim, t_video): a frame never depends on another one."""
    idx = np.arange(n)
    R_c = crowd_scale * R_h
    # the crowd is laid out in arclength around the hero (window of the same extent as +-w_tau at the hero's place): every molecule then moves
    # at the hero's speed times (1 + eps), whatever the 1D model does to the local velocity (R1)
    s_h = float(np.interp(sim, track.t, track.s))
    s_r = float(np.interp(sref, track.t, track.s))
    if win is not None:
        Wd = float(win)                      # half width of the window in arclength, one constant per shot (the plan): the crowd never breathes
    else:
        Wd = 0.5 * (float(np.interp(min(sim + w_tau, track.t_end), track.t, track.s)) - float(np.interp(max(sim - w_tau, 0.0), track.t, track.s)))
        Wd = max(Wd, 0.6 * float(np.linalg.norm(np.asarray(hero_pos, float) - np.asarray(cam, float))), 1e-3)      # the window always covers the screen
    ds = (par.u0[idx] * Wd + par.eps[idx] * (s_h - s_r) + Wd) % (2.0 * Wd) - Wd
    s_i = s_h + ds
    valid = (s_i >= 0.0) & (s_i <= float(track.s[-1]))               # nothing before the start or beyond the end of the track (no pile up at the ends)
    tau = np.clip(np.interp(np.clip(s_i, 0.0, float(track.s[-1])), track.s, track.t), 0.0, track.t_end)
    C = interp_xyz(track, tau)
    d = max(1e-3, 0.004 * w_tau)
    tg = interp_xyz(track, np.clip(tau + d, 0.0, track.t_end)) - interp_xyz(track, np.clip(tau - d, 0.0, track.t_end))
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    s = np.interp(tau, track.t, track.s)
    sgw = None
    if straight is not None:
        C, tg, sgw = straight(C, tg, s)
    v = np.asarray(hero_pos, float) - np.asarray(cam, float)
    v /= np.linalg.norm(v)
    # the half disc facing away from the camera is fixed at the hero (view direction projected on the cross-section there) and carried along the track
    # with the smallest rotation (parallel transport): in a bend the lanes of the crowd keep their place instead of spinning around the axis (R1)
    th = interp_xyz(track, np.array([min(sim + d, track.t_end)]))[0] - interp_xyz(track, np.array([max(sim - d, 0.0)]))[0]
    th /= max(float(np.linalg.norm(th)), 1e-12)
    eh = v - (th @ v) * th
    eh = eh / np.linalg.norm(eh) if np.linalg.norm(eh) > 1e-4 else np.cross(th, [0, 0, 1.0])
    e1 = eh[None, :] - (tg @ eh)[:, None] * tg
    nrm = np.linalg.norm(e1, axis=1, keepdims=True)
    e1 = np.where(nrm > 1e-4, e1 / np.maximum(nrm, 1e-9), np.cross(tg, [0, 0, 1.0]))
    if half_disc and "sg_steam_outlet" in [sg["name"] for sg in track.segments]:
        # fix round 3: loop 1 of the steam line is a HALF pipe (lib3d.cut_frames: horizontal runs lose the top half, vertical runs the half facing the camera, blended).
        # The crowd lives in the KEPT half (opposite to u), so the molecules sit between the walls that exist: the trough below the axis in the horizontal run,
        # the half behind the cut plane in the nozzle and the vertical stub.
        zs = [sg for sg in track.segments if sg["name"] in ("sg_steam_outlet", "main_steam_line")]
        zone = (s >= float(track.s_at(zs[0]["t_enter_s"]))) & (s <= float(track.s_at(zs[-1]["t_exit_s"])))
        if np.any(zone):
            u = cut_side(tg)
            e1 = np.where(zone[:, None], -u, e1)
    e2 = np.cross(tg, e1)
    rl = rad_fn(s)
    amp = float(agit_amp(a_mean)) * 2.0 * R_c
    margin = H2O_EXT * R_c * 1.03 + amp
    r_max = np.maximum(np.minimum(0.93 * rl - margin, 0.79 * rl - 1.75 * amp), 0.0)      # molecule centre plus jiggle stay within 0.8 of the inner radius (R2)
    dphi, rf = wander(par, idx, t_video)
    phi = par.phi[idx] * (1.0 if half_disc else 2.0) + dphi
    r = r_max * np.sqrt(par.rho[idx]) * np.clip(rf, 0.0, 1.0 / 0.93 * 0.93)
    r = np.minimum(r, r_max)
    off = r[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    if sgw is not None and np.any(sgw > 0.0):
        # fix round (spec 6): over the separators and the dryers the molecules spread evenly over the whole width of the shell (across the screen) in a shallow slice
        # behind the cut plane, not along the hero's line; the width follows the radius table, so the crowd converges toward the outlet nozzle after the dryers
        # fix round 2: the cut plane of the shell is the vertical plane through the axis along NRM (data/geometry.json divider plate azimuth 45 deg; the removed half
        # is on the -ELL side): the molecules spread along NRM and sit in a thin slice at the plane (a little behind it), so that none is hidden by the cut face of
        # the dryer pack or floats in front of the shell
        lat = np.clip(par.phi[idx] / (0.5 * math.pi) + 0.5 * dphi, -1.0, 1.0)
        dep = -0.03 + 0.17 * par.rho[idx]
        lat_s = lat * np.sqrt(np.maximum(1.0 - dep * dep, 0.0))
        off_sg = (lat_s * r_max)[:, None] * SG_NRM[None, :] + (dep * r_max)[:, None] * SG_ELL[None, :]
        off = off * (1.0 - sgw)[:, None] + off_sg * sgw[:, None]
    jg = jiggle(par.jph[idx], ph_jig, amp)
    # the jiggle may move the molecule, but never beyond the margin that was reserved for it
    P = C + off + jg
    ok = (r_max > 0.0) & valid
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


# ---------------------------------------------------------------------------
# Hand-built close-ups (relay 1, relay 2, boiling): layout and timeline (shared by the plan, the renderer and the checks)
# ---------------------------------------------------------------------------
TUBE_OD, TUBE_WALL = 0.01748, 0.00102          # data/geometry.json steam_generator.tube_od, tube_wall (WC p182)
WALL_SCALE = 2.5                               # the wall is drawn 2.5 times thicker than the real one, so that its gradient and lattice read
R_REL = 0.0008                                 # oxygen radius of every molecule of the tube close-ups (about 6 % of the tube inner diameter)
CROWD_SCALE = 0.8
PITCH_F = 2.0                                  # tube pitch / OD of the close-ups (symbolic: the real bundle is 1.25 to 1.4, too tight for the water between tubes to read)
SUB_R = 0.0009                                 # oxygen radius of the hero in the subchannel close-up (m)
ZC0 = 0.004                                    # scene axial origin: the camera starts there and moves with the flow


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def flow_layout(which, TR):
    """Frame of a tube close-up: base point, w (across the tubes), n (normal to the cut plane, away from the camera), ax (tube axis), tube radii,
    pitch, the side of the outside water (+1 relay 1 and boiling: +w, -1 relay 2: -w) and the tube columns."""
    r_o = TUBE_OD / 2
    r_i = r_o - WALL_SCALE * TUBE_WALL
    pitch = PITCH_F * TUBE_OD
    if which == 2:
        base = TR["m2"].pos(TR["m2"].events["handoff_2"])
        el = math.radians(32.0)
        c_dir = np.array([math.cos(el), 0.0, math.sin(el)])
        ax = np.array([0.0, 1.0, 0.0])
        n_dir = -c_dir
        w_dir = unit(np.cross(ax, n_dir))
        side = -1.0
    else:
        base = TR["m1"].pos(TR["m1"].events["handoff_1"])
        c_dir = np.array([math.cos(math.radians(-62.0)), math.sin(math.radians(-62.0)), 0.0])
        ax = np.array([0.0, 0.0, 1.0])
        n_dir = -c_dir
        w_dir = unit(np.cross([0, 0, 1.0], c_dir))
        side = 1.0
    ks = (-1, 0, 1)
    lay = dict(which=which, base=np.asarray(base, float), w=w_dir, n=n_dir, ax=ax, r_o=r_o, r_i=r_i, pitch=pitch, side=side, ks=ks,
               R=R_REL, Rc=CROWD_SCALE * R_REL, L=0.30)
    lay["gap_c"] = side * (r_o + 0.5 * (pitch - 2 * r_o))          # centre of the water gap between the central tube and its neighbour on the outside
    return lay


def lay_P(lay, w, n, z):
    return lay["base"] + lay["w"] * w + lay["n"] * n + lay["ax"] * z


def pulse(x, a, b, c):
    """0 before a, rises to 1 at b, falls back to 0 at c."""
    return float(smoothstep((x - a) / max(b - a, 1e-9)) * (1.0 - smoothstep((x - b) / max(c - b, 1e-9))))


CHAIN_T1, CHAIN_DUR = 7.4, 13.8               # film v4: relay 1 (7.4 s) and the boiling (6.4 s) are one scene of 13.8 s
CHAIN_CF_BOIL, CHAIN_CF_TRANS = 0.6, 1.2      # the camera follows the flow at 1.0 in relay 1, then at 0.6 (the nucleation sites stay in frame) after a smooth transition


def zoff(which, tt):
    """Height (m) of the camera centre above the scene origin ZC0 at scene time tt: the camera follows the flow at the fraction CFOL of its speed. The chain
    relay 1 + boiling (which 4) follows it at 1.0, then at 0.6 after CHAIN_T1 (analytic integral of a smoothstep, no state)."""
    v0 = FlowTimeline.V0[which]
    if which != 4 or tt <= CHAIN_T1:
        return FlowTimeline.CFOL[which] * v0 * tt
    u = (tt - CHAIN_T1) / CHAIN_CF_TRANS
    d = 1.0 - CHAIN_CF_BOIL
    iu = (u ** 3 - 0.5 * u ** 4) if u < 1.0 else 0.5 + (u - 1.0)                 # integral of the smoothstep 3u^2 - 2u^3
    return v0 * (tt - d * CHAIN_CF_TRANS * iu)


class FlowTimeline:
    """State of a tube close-up at scene time tt (s): visibility, temperatures, agitation of the two sides (near the wall and far from it),
    the wall, the tags. All the agitation phases are integrated over the frames of the scene (no phase jump, no flicker)."""
    V0 = {1: 0.0085, 2: 0.0085, 3: 0.0085, 4: 0.0085}        # world flow speed of the scene (m/s of video time): 0.12 frame heights per second at fh 0.07 m
    CFOL = {1: 1.0, 2: 1.0, 3: 0.6, 4: 1.0}               # fraction of the flow speed followed by the camera (4: the chain relay 1 + boiling, see chain_zoff)
    HERO_BORN = (3.0, 3.8)

    def __init__(self, which, dur, num, fps=30.0):
        self.which, self.dur, self.fps, self.num = which, dur, fps, num
        n = int(round(dur * fps)) + 1
        self.tt = np.arange(n) / fps
        ch = {k: np.zeros(n) for k in ("in_far", "in_near", "out_far", "out_near", "m_old", "m_new", "wall")}
        self.T = {k: np.zeros(n) for k in ("old", "new")}
        for i, t in enumerate(self.tt):
            st = self._raw(t)
            for k in ch:
                ch[k][i] = st["a"][k]
            for k in self.T:
                self.T[k][i] = st["T"][k]
        self.tab = {k: agit_tables(v, fps) for k, v in ch.items()}

    # temperatures and levels (the scene ranges of the spec: relay 1 230 to 327 degC, relay 2 27 to 43, boiling uses the relay 1 scale)
    def _raw(self, t):
        w, num = self.which, self.num
        if w == 4:             # film v4: relay 1 then the boiling, ONE continuous scene (no cut, no jump of agitation phase): relay 1 values, blended into the boiling ones
            a1, a3 = self._raw1(t, 1), self._raw1(t - CHAIN_T1, 3)
            g = float(smoothstep((t - CHAIN_T1) / 1.0))
            a = {k: (1 - g) * a1["a"][k] + g * a3["a"][k] for k in a1["a"]}
            a["m_new"] = (1 - g) * a1["a"]["m_new"] + g * min(1.0, a1["a"]["m_new"] + 0.25 * float(smoothstep((t - CHAIN_T1 - 0.5) / 3.0)))
            return dict(a=a, T=dict(old=a1["T"]["old"], new=a1["T"]["new"]))
        return self._raw1(t, w)

    def _raw1(self, t, w):
        num = self.num
        if w == 1:
            lo, hi = 230.0, 327.0
            T_p, T_m2_in, T_m2_out = num["m1_handoff_T"], num["m2_in_T"], num["t_sat"]
            a_in = agit_level(T_p, lo, hi)
            near = pulse(t, 0.3, 1.2, 2.6)
            a_in_far = a_in * 0.85
            a_in_near = a_in_far + (1.0 - a_in_far) * near
            base = agit_level(T_m2_in, lo, hi)
            a_out_near = base + (0.95 - base) * float(smoothstep((t - 2.8) / 1.4))
            a_out_far = base + 0.25 * float(smoothstep((t - 3.4) / 2.0))
            T_old = T_p - 22.0 * float(smoothstep((t - 3.4) / 2.2))
            T_new = T_m2_in + (T_m2_out - T_m2_in) * float(smoothstep((t - 3.2) / 3.2))
            a_wall = a_in
        elif w == 2:
            lo, hi = 27.0, 43.0
            T_steam, T_c_in, T_c_out = num["m2_cond_T"], num["cw_in_T"], num["m3_start_T"]
            a_out = agit_level(T_steam, lo, hi)
            near = pulse(t, 0.3, 1.2, 2.6)
            a_out_far = a_out * 0.85
            a_out_near = a_out_far + (1.0 - a_out_far) * near
            base = agit_level(T_c_in, lo, hi)
            a_in_near = base + (0.85 - base) * float(smoothstep((t - 2.8) / 1.4))
            a_in_far = base + 0.25 * float(smoothstep((t - 3.4) / 2.0))
            T_old = T_steam - 7.0 * float(smoothstep((t - 2.2) / 1.8))                       # the steam molecule lands on the film and cools
            T_new = T_c_in + (T_c_out - T_c_in) * float(smoothstep((t - 3.2) / 3.2))
            a_wall = a_out
        else:
            lo, hi = 230.0, 327.0
            T_in, T_sat = num["m2_in_T"], num["t_sat"]
            T_old = T_in
            T_new = T_in + (T_sat - T_in) * float(smoothstep((t - 0.2) / 3.0))
            a_in_far = a_in_near = 0.8
            a_out_far = agit_level(T_in, lo, hi) + 0.1 * float(smoothstep(t / 3.0))
            a_out_near = a_out_far + 0.25 * float(smoothstep((t - 0.5) / 2.5))
            a_wall = 0.5
        a = dict(in_far=a_in_far, in_near=a_in_near, out_far=a_out_far, out_near=a_out_near, wall=a_wall,
                 m_old=agit_level(T_old, lo, hi), m_new=agit_level(T_new, lo, hi) if w != 3 else min(1.0, agit_level(T_new, lo, hi) + 0.25 * float(smoothstep((t - 0.5) / 3.0))))
        return dict(a=a, T=dict(old=T_old, new=T_new))

    def at(self, tt):
        i = int(min(max(round(tt * self.fps), 0), len(self.tt) - 1))
        d = self.dur
        t = self.tt[i]
        st = dict(fade=float(min(smoothstep(t / 0.5), 1.0 - smoothstep((t - (d - 0.5)) / 0.5))), zt=self.V0[self.which] * t, v0=self.V0[self.which],
                  cf=self.CFOL[self.which], zoff=round(zoff(self.which, t), 6))
        for k, (a, ph, pt) in self.tab.items():
            st[k] = [round(float(a[i]), 4), round(float(ph[i]), 4), round(float(pt[i]), 4)]
        st["T_old"], st["T_new"] = round(float(self.T["old"][i]), 2), round(float(self.T["new"][i]), 2)
        b0, b1 = self.HERO_BORN
        st["born"] = float(smoothstep((t - b0) / (b1 - b0))) if self.which != 3 else 1.0
        st["front"] = float(smoothstep((t - 1.4) / 0.5) * (1.0 - 0.6 * smoothstep((t - 3.4) / 1.0))) if self.which != 3 else 0.0
        st["front_ph"] = (t / 1.5) % 1.0
        st["old_vis"] = 1.0
        st["tag_a"] = float(smoothstep((t - 3.4) / 0.3) * (1.0 - smoothstep((t - (3.4 + 3.2)) / 0.3))) if self.which != 3 else 0.0
        return st


# ---------------------------------------------------------------------------
# Hero paths of the close-ups (pure functions: the plan puts the temperature tags on them, the checks measure R1 on them)
# ---------------------------------------------------------------------------
BT_N, BT_D, BT_M0, BT_M1, B_RMAX = 0.6, 2.4, 3.2, 4.3, 0.0034      # boiling: nucleation, detachment, merge start and end (s), final bubble radius (m)


def dart(rng, n, sampler, accept, min_dist):
    """Blue noise points: sampler(k) -> candidate (k, 2), accept(q) -> bool mask, min spacing min_dist."""
    pts = np.zeros((0, 2))
    for _ in range(60):
        q = sampler(max(4 * n, 600))
        q = q[accept(q)]
        for p in q:
            if len(pts) >= n:
                break
            if len(pts) == 0 or np.min(np.sum((pts - p) ** 2, axis=1)) > min_dist ** 2:
                pts = np.vstack([pts, p])
        if len(pts) >= n:
            break
    return pts


def chains(rng, q, dz_mean, z_lo=-0.09, z_hi=0.11):
    """Repeat every lane (w, n) along the tube axis: z positions spaced by about dz_mean (a lane shares one speed offset)."""
    out_q, out_z, out_e = [], [], []
    for lane, p in enumerate(q):
        dz = dz_mean * rng.uniform(0.85, 1.25)
        z = z_lo + rng.uniform(0.0, dz)
        e = rng.uniform(-SPREAD, SPREAD)
        while z < z_hi:
            out_q.append(p)
            out_z.append(z)
            out_e.append(e)
            z += dz
    return np.array(out_q), np.array(out_z), np.array(out_e)


def flow_crowd(which, lay):
    """Persistent random layout of the molecules of a tube close-up (pure numpy, the same draws as in v3): inside the tube, outside between the tubes,
    the liquid film of relay 2 and the boiling sites with the offsets of the molecules inside the bubbles. which: 1 relay 1, 2 relay 2, 3 boiling."""
    r_o, r_i, pitch = lay["r_o"], lay["r_i"], lay["pitch"]
    R, Rc = lay["R"], lay["Rc"]
    rng = np.random.default_rng(10 + which)
    ex = H2O_EXT * Rc * 1.06
    amp_max = 0.3 * 2.0 * R
    mg = ex + amp_max + 0.12 * R
    # inside the tube: half disc behind the cut plane, strictly inside the inner wall
    r_max = r_i - mg
    n_in = {1: 40, 2: 40, 3: 40}[which]
    inside = None
    if n_in:
        def samp(k):
            rr = r_max * np.sqrt(rng.random(k))
            th = rng.random(k) * math.pi
            return np.stack([rr * np.cos(th), rr * np.sin(th)], axis=1)
        q = dart(rng, n_in, samp, lambda q: q[:, 1] > Rc * 1.3, Rc * 2.7)
        inside = chains(rng, q, 0.017)
    # outside: between the tubes, behind the cut plane, never in a tube footprint (all rows) with the molecule extent
    cent = [(k * pitch, 0.0) for k in lay["ks"]] + [((k + (0.5 if row % 2 else 0.0)) * pitch, nn) for row, nn in ((1, pitch * 0.866),) for k in range(-3, 3)]
    cent = np.array(cent)
    w_lo, w_hi = -0.95 * pitch, 1.9 * pitch
    if which == 2:
        w_lo, w_hi = -1.9 * pitch, 0.95 * pitch

    def acc_out(q):
        ok = (q[:, 1] > Rc * 1.3) & (q[:, 1] < 0.040)
        for c in cent:
            ok &= np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) > r_o + mg
        return ok
    n_out = {1: 170, 2: 70, 3: 190}[which]
    q = dart(rng, n_out, lambda k: np.stack([rng.uniform(w_lo, w_hi, k), rng.uniform(0.0, 0.040, k)], axis=1), acc_out, Rc * (3.4 if which != 2 else 5.5))
    z0 = rng.uniform(-0.09, 0.11, len(q))
    outside = (q, z0)
    film = None
    if which == 2:        # liquid film on the outer wall of the central tube: a dense thin layer of cold molecules
        side = lay["side"]

        def samp_f(k):
            d = rng.uniform(1.8 * Rc, 4.2 * Rc, k)
            th = rng.uniform(0.08, 1.2, k)
            return np.stack([side * (r_o + d) * np.cos(th), (r_o + d) * np.sin(th)], axis=1)
        q = dart(rng, 48, samp_f, lambda q: np.ones(len(q), bool), Rc * 3.2)
        z0 = rng.uniform(-0.09, 0.11, len(q))
        film = (q, z0)
    sites, bm_off = None, None
    if which == 3:        # boiling bubbles: sites on the tube surfaces (flow frame), growth then detachment and rise at 1.15 x the flow speed
        nb = 14
        combos = [(0, 1), (1, -1), (1, 1), (0, -1), (2, -1), (-1, 1)]
        sites = []
        for i in range(nb):
            k, side_ = combos[i % len(combos)]
            sites.append(dict(k=k, side=side_, z=rng.uniform(-0.03, 0.05), t0=rng.uniform(-6, 5.0), per=rng.uniform(3.6, 5.2), rmax=rng.uniform(0.0012, 0.0026)))
        bm_off = rng.uniform(-0.55, 0.55, (nb + 1, 4, 2))          # molecules inside a bubble (offsets in bubble radii)
    return dict(inside=inside, outside=outside, cent=cent, film=film, sites=sites, bm_off=bm_off)


LIQ_W = 0.045                  # half height of the window of the liquid crowd (m): the layout is periodic in z with period 2 LIQ_W
LIQ_SLICE = 0.0062             # depth of the packed liquid slice behind the cut face (m): two or three layers of molecules, the crowd reads as a dense liquid
LIQ_PACK = 4.5
LIQ_PACK_BOIL = 3.9                 # minimal distance between two liquid molecules, in crowd oxygen radii (the H2O extent is 4.4: almost touching)


def packed_points(rng, box, min_dist, accept, period_z=None, n_try=30000, n_max=100000):
    """Blue noise points (x, y, z) in a box ((x0, y0, z0), (x1, y1, z1)), periodic along z when period_z is given. Deterministic."""
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    cand = rng.uniform(lo, hi, (n_try, 3))
    cand = cand[accept(cand)]
    pts = np.zeros((0, 3))
    d2 = min_dist * min_dist
    for q in cand:
        if len(pts):
            dd = pts - q
            if period_z:
                dd[:, 2] -= period_z * np.round(dd[:, 2] / period_z)
            if np.min(np.einsum("ij,ij->i", dd, dd)) < d2:
                continue
        pts = np.vstack([pts, q])
        if len(pts) >= n_max:
            break
    return pts


def packed_hex(rng, n_lo, n_hi, z_lo, z_hi, min_dist, jitter=0.12):
    """Jittered hexagonal packing of a flat layer: returns (n, z) of points at least about min_dist apart (a 'liquid layer' of molecules almost touching).
    The z extent is rounded to a whole number of rows, so that the layer is periodic along z. Deterministic."""
    a = min_dist * 1.10
    rows = max(int(round((z_hi - z_lo) / (a * 0.866))), 1)
    dz = (z_hi - z_lo) / rows
    pts = []
    k = 0
    for iz in range(rows):
        off = 0.5 * a if iz % 2 else 0.0
        for x in np.arange(n_lo + off, n_hi, a):
            pts.append((x, z_lo + iz * dz))
            k += 1
    P = np.array(pts)
    P += rng.uniform(-jitter * a, jitter * a, P.shape)
    return P[:, 0], P[:, 1]


def flow_crowd_liquid(lay):
    """Film v4 liquid crowd of the boiling close-up: packed (molecules almost touching), only in a thin slice behind the cut face, every molecule
    of the liquid moves at the same speed (a liquid flows as one). Returns dict(inside=(q (n, 2), z0), outside=(q, z0), sites, bm_off) with the
    boiling sites of flow_crowd."""
    r_o, r_i, pitch = lay["r_o"], lay["r_i"], lay["pitch"]
    R, Rc = lay["R"], lay["Rc"]
    rng = np.random.default_rng(31)
    ex = H2O_EXT * Rc * 1.0
    mg = ex + 0.12 * R
    md = LIQ_PACK_BOIL * Rc
    P2 = 2.0 * LIQ_W
    # inside the tube (primary water): half disc strictly inside the inner wall
    r_max = r_i - mg
    pin = packed_points(rng, ((-r_max, Rc * 1.3, -LIQ_W), (r_max, min(r_max, LIQ_SLICE), LIQ_W)), md,
                        lambda q: np.hypot(q[:, 0], q[:, 1]) < r_max, P2)
    # outside, between the tubes: never inside a tube footprint (central row), thin slice
    cent = [(k * pitch, 0.0) for k in lay["ks"]]
    w_lo, w_hi = -0.95 * pitch, 1.9 * pitch

    def acc(q):
        ok = np.ones(len(q), bool)
        for c in cent:
            ok &= np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) > r_o + mg
        return ok
    pout = packed_points(rng, ((w_lo, Rc * 1.3, -LIQ_W), (w_hi, LIQ_SLICE, LIQ_W)), md, acc, P2, n_try=110000)
    base = flow_crowd(3, lay)
    return dict(inside=(pin[:, :2], pin[:, 2]), outside=(pout[:, :2], pout[:, 2]), sites=base["sites"], bm_off=base["bm_off"])


def boil_bubbles(lay, sites, tt, zc0, v0):
    """All bubbles of the boiling close-up at scene time tt: list of (centre w, centre z, radius, visibility, site index); the last one is the hero's (index -1)."""
    out = []
    for i, s in enumerate(sites):
        u = ((tt - s["t0"]) / s["per"]) % 1.0
        grow = 0.62
        r = s["rmax"] * math.sqrt(min(u / grow, 1.0))
        z = zc0 + s["z"] + (0.0 if u < grow else 1.15 * v0 * (u - grow) * s["per"])
        w = s["k"] * lay["pitch"] + s["side"] * (lay["r_o"] + 0.85 * r)
        vis = float(smoothstep(u / 0.08) * (1.0 - smoothstep((u - 0.96) / 0.04)))
        if r > 0.0002 and vis > 0.02:
            cyc = int(math.floor((tt - s["t0"]) / s["per"]))
            out.append((w, z, r, vis, i, cyc, u))
    wb, zb, rb = boil_bubble(lay, tt, zc0, v0)
    if rb > 0.0002:
        out.append((wb, zb, rb, 1.0, -1, 0, 0.0))
    return out


BUB_ACC, BUB_TAU = 8.0, 0.5            # film v4: after the detachment a bubble accelerates up to about 9 x the flow speed (buoyancy) and leaves the frame
BUB_TOP = 0.052                        # a bubble that rose above this height over the camera centre (m) is out of the frame: it is dropped, never faded


def bubble_rise(y, v0):
    """Height gained y seconds after the detachment: the speed goes from 1.15 v0 to (1.15 + BUB_ACC) v0 with the time constant BUB_TAU."""
    return v0 * (1.15 * y + BUB_ACC * (y - BUB_TAU * (1.0 - math.exp(-y / BUB_TAU))))


def chain_boil(tt, v0):
    """Chain (which 4): time since the start of the boiling and the scene origin zc0 for which the boiling functions put the nucleation site of the hero
    where the hero is when it reaches it (the hero flows up the wall at v0 from relay 1, continuous)."""
    z_site = ZC0 + 0.006 + v0 * (CHAIN_T1 + BT_N)
    return tt - CHAIN_T1, z_site + 0.015 - v0 * BT_M1 + 1.15 * v0 * (BT_M1 - BT_D)


def chain_sites(sites):
    """Nucleation sites of the chain: the boiling starts after relay 1, the first bubbles of the sites appear one after the other in the first 3 s."""
    out = []
    for i, s_ in enumerate(sites):
        d = dict(s_)
        d["t0"] = 0.4 + 3.0 * ((i * 0.618034) % 1.0)
        out.append(d)
    return out


def boil_bubbles_v4(lay, sites, tt, zc0, v0, cf, zc=None, start_gate=False):
    """Film v4 bubbles of the boiling close-up: born small on their site, grow, detach, then rise faster and faster up to the top edge of the frame
    (no fade out in the middle of the frame). The previous cycle of a site is kept while its bubble is still in the frame. Same tuples as boil_bubbles
    (centre w, centre z, radius, visibility, site index, cycle, cycle phase); the last one is the hero's."""
    out = []
    zc = zc0 + cf * v0 * tt if zc is None else zc
    grow = 0.62
    for i, s in enumerate(sites):
        c_now = int(math.floor((tt - s["t0"]) / s["per"]))
        for cyc in (c_now, c_now - 1):
            x = tt - s["t0"] - cyc * s["per"]
            if start_gate and cyc < 0:
                continue
            u = x / s["per"]
            r = s["rmax"] * math.sqrt(min(u / grow, 1.0))
            z = zc0 + s["z"] + (0.0 if u < grow else bubble_rise(x - grow * s["per"], v0))
            if r <= 0.0002 or z - zc > BUB_TOP:
                continue
            out.append((s["k"] * lay["pitch"] + s["side"] * (lay["r_o"] + 0.85 * r), z, r, float(smoothstep(u / 0.08)), i, cyc, u))
    wb, zb, rb = boil_bubble(lay, tt, zc0, v0)
    if rb > 0.0002:
        out.append((wb, zb, rb, 1.0, -1, 0, 0.0))
    return out


def wrap_sym(x, w):
    """Wrap x into [-w, w)."""
    return (x + w) % (2.0 * w) - w


def plane_crowd_world(par, wn, z0, dwall, lay, tt, v0, zc, zc0, cf, W, a_far, a_near, ph, R_h, d0=0.004):
    """Centres (n, 3) of a close-up crowd (the molecules of one PlaneCrowd), the offset along the tube axis from the frame centre, the agitation level
    of every molecule and the jiggle that is part of the centres. Pure numpy (the plan places the leader dots on given molecules)."""
    n = len(wn)
    idx = np.arange(n)
    a_i = a_far + (a_near - a_far) * np.exp(-np.asarray(dwall) / d0)
    amp = agit_amp(a_i) * 2.0 * R_h
    dz = wrap_sym(z0 - zc0 + (1.0 + par.eps[idx] - cf) * v0 * tt, W)
    dphi, rf = wander(par, idx, tt)
    wn2 = wn + 0.12 * R_h * np.stack([np.sin(dphi * 3.0), np.cos(dphi * 3.0)], axis=1)
    jg = jiggle(par.jph[idx], ph, amp)
    P = lay["base"] + lay["w"] * wn2[:, 0:1] + lay["n"] * wn2[:, 1:2] + lay["ax"] * (zc + dz)[:, None] + jg
    return P, dz, a_i, jg


def hero_bubble_r(tt):
    if tt < BT_N:
        return 0.0
    return B_RMAX * math.sqrt(min((tt - BT_N) / (BT_D - BT_N), 1.0))


def boil_z_site(zc0, v0):
    v_b = 1.15 * v0
    return zc0 - 0.015 + v0 * BT_M1 - v_b * (BT_M1 - BT_D)


def boil_bubble(lay, tt, zc0, v0):
    """(centre w, centre z, radius) of the hero's bubble: nucleates on the tube, grows, detaches at BT_D and rises at 1.15 x the flow speed."""
    r = hero_bubble_r(tt)
    z = boil_z_site(zc0, v0)
    if tt > BT_D:
        z += 1.15 * v0 * (tt - BT_D)
    return lay["r_o"] + 0.85 * r, z, r


HERO_WALL_GAP = 0.0019         # distance of the hero from the outer wall of the tube while it waits for the bubble (m)
HERO_TAKEN = (0.35, 1.5)        # the bubble takes the hero in: start after BT_N (s), duration (s)


def boil_hero(lay, tt, zc0, v0):
    """Film v4 (spec 7): the hero flows up the wall in the liquid, slows down at the nucleation site, a bubble grows on that site and takes it in,
    then it rises with the bubble. No molecule appears from nowhere."""
    wb, zb, rb = boil_bubble(lay, tt, zc0, v0)
    z_site = boil_z_site(zc0, v0)
    x = tt - BT_N
    z_free = z_site + v0 * (x if x < 0.0 else 0.35 * (1.0 - math.exp(-x / 0.35)))
    w_free = lay["r_o"] + HERO_WALL_GAP
    g = float(smoothstep((tt - BT_N - HERO_TAKEN[0]) / HERO_TAKEN[1]))
    return lay_P(lay, w_free * (1 - g) + wb * g, 2.6 * lay["R"], z_free * (1 - g) + zb * g)


def hero_paths(lay, which, tt, zc0, v0):
    """World centres (before the jiggle) of the old and the new hero of a close-up. Everything travels with the flow (R1): z = z0 + v0 t."""
    R, Rc, r_o, side = lay["R"], lay["Rc"], lay["r_o"], lay["side"]
    zt = v0 * tt
    if which == 1:
        return lay_P(lay, -0.0011, 2.6 * R, zc0 - 0.004 + zt), lay_P(lay, lay["gap_c"], 2.6 * R, zc0 + 0.006 + zt)
    if which == 2:
        g = float(smoothstep((tt - 0.8) / 2.6))
        w_start, w_end = side * (r_o + 0.0105), side * (r_o + 4.2 * Rc)
        return (lay_P(lay, w_start + (w_end - w_start) * g, 2.6 * R, zc0 + 0.004 + zt), lay_P(lay, 0.0009, 2.6 * R, zc0 - 0.004 + zt))
    if which == 4:
        T1 = CHAIN_T1
        w_wall = lay["r_o"] + HERO_WALL_GAP
        z_new = zc0 + 0.006 + v0 * tt                    # the new molecule is already at the outer wall, flowing up with the water
        old = lay_P(lay, -0.0011, 2.6 * R, zc0 - 0.004 + zt)
        if tt <= T1:
            return old, lay_P(lay, w_wall, 2.6 * R, z_new)
        tb, zb0 = chain_boil(tt, v0)
        return old, boil_hero(lay, tb, zb0, v0)
    p = boil_hero(lay, tt, zc0, v0)
    return p, p


# ---------------------------------------------------------------------------
# Condenser cut-away (section 5): tube lattice of the first shell, identical to turbine.bank_lattice (same constants, no bpy)
# ---------------------------------------------------------------------------
COND = dict(xc=91.0, ay=0.0, ycut=-1.0, length=14.0, width=11.0, height=23.77, flange_z=8.5, bundle_top=-3.0, hotwell_z=8.5 - 23.77, hotwell_h=200.6 / (11.0 * 14.0),
            tube_od=0.0254, tubes_per_shell=19932, pitch_f=1.5, lane=1.2, bank_w=4.0, lane_s=0.34)


# Film v4 (spec section 5): the steam hero of the condenser comes down the middle of the steam space. The m2 track leaves the LP exhaust at x = 96.1 m and
# runs along the shell corner (x = 96.5, y = -1.1); the condenser close-up moves it onto this lane, from the LP exhaust (z_from) to z_to, and keeps it there.
COND_LANE = dict(x=92.4, y=1.6, z_from=11.32, z_to=7.0)


def cond_lane(p):
    """Position of the steam hero in the condenser close-up for the track position p (x, y, z): the lateral move is a smoothstep of the height."""
    p = np.asarray(p, float)
    c = COND_LANE
    w = float(smoothstep((c["z_from"] - p[2]) / (c["z_from"] - c["z_to"])))
    return np.array([p[0] + w * (c["x"] - p[0]), p[1] + w * (c["y"] - p[1]), p[2]])


COND_SYM_OD = 0.24                  # symbolic tube outer diameter of the condenser close-up (m): the real tubes (25.4 mm, 10 000 per bank) are sub-pixel at this scale


def condenser_lattice(od=None):
    """Tube centres (x, z) of both banks of the first shell (m, world), after turbine.bank_lattice. With od (symbolic tubes, larger and fewer) the bank keeps
    its footprint (width and height of the real bank, same lanes) and holds as many tubes of that diameter as fit at the same relative pitch."""
    c = COND
    d0 = c["tube_od"]
    p0 = c["pitch_f"] * d0
    n_real = c["tubes_per_shell"] // 2
    nc0 = int(c["bank_w"] / p0)
    rows0 = int(math.ceil(n_real / (nc0 - 0.5)))
    if od is None:
        p, nc, rows, n_bank, tube = p0, nc0, rows0, n_real, d0
    else:
        p = c["pitch_f"] * od
        nc = int(c["bank_w"] / p)
        rows = int(round(rows0 * p0 * math.sqrt(3) / 2 / (p * math.sqrt(3) / 2)))
        n_bank, tube = int(rows * (nc - 0.5)), od
    dz = p * math.sqrt(3) / 2
    c_lane, r_lane = nc // 2, int(rows * 0.45)
    pts = []
    for r in range(rows):
        off = 0.0 if r % 2 == 0 else p / 2
        n_in = nc if r % 2 == 0 else nc - 1
        for k in range(n_in):
            pts.append((k * p + off + (c["lane_s"] if k >= c_lane else 0.0), -r * dz - (c["lane_s"] if r >= r_lane else 0.0)))
    pts = np.array(pts[:n_bank])
    x_east = c["lane"] / 2 + pts[:, 0]
    z = c["bundle_top"] + pts[:, 1] - tube / 2
    return np.concatenate([c["xc"] + x_east, c["xc"] - x_east]), np.concatenate([z, z])


# ---------------------------------------------------------------------------
# Fill close-up (spec section 7, revised): one fill sheet seen from the side, in cut. Symbolic choices (documented in the check report):
# the sheet is drawn flat (its 2 cm flutes are not resolved at the molecule size), the gap to the next sheet is 0.62 m so that the air arrows read.
# ---------------------------------------------------------------------------
FILL_GAP = 0.62           # distance between the front face of the film sheet and the next sheet (m)
FILL_CUT = 0.30           # the near clip plane lies this far in front of the hero plane (m); no molecule is drawn in front of it plus a margin
FILL_AIR_V = 0.44          # on-screen speed of the air arrows (m/s): the hero's own speed in the air
FILL_STANDOFF = 0.05      # the film molecules float this far in front of the sheet face (m): their hydrogens never touch the slab
FILL_DETACH = 0.20        # sideways move of the hero from the film surface into the gap when it evaporates (m)
FILL_Z_LO, FILL_Z_HI = 7.2, 9.8


def fill_layout(TR):
    """Geometry of the fill close-up from the track of m3: hero plane y, front face of the sheet, x of the film layer, middle of the gap."""
    tr = TR["m3"]
    seg = next(sg for sg in tr.segments if sg["name"] == "tower_fill")
    p = np.asarray(tr.pos(float(seg["t_enter_s"])), float)
    R = ZONE_R["m3"]["tower_fill"]
    x_front = float(p[0])                         # centre of the film molecules (and of the hero while it sits on the film)
    x_sheet = x_front - 1.1 * R - FILL_STANDOFF   # front face of the sheet
    return dict(y_c=float(p[1]), x_front=x_front, x_sheet=x_sheet, x_gap=x_sheet + 0.46, x_next=x_sheet + FILL_GAP,
                sim_enter=float(seg["t_enter_s"]))


def fill_detach(shot, tt):
    """Sideways offset of the hero from the film layer (m): zero on the film (shot 'fill'), then it leaves the surface during the first second of 'fill2'."""
    if shot != "fill2":
        return 0.0
    u = min(max((tt - 0.1) / 0.8, 0.0), 1.0)
    return FILL_DETACH * u * u * (3.0 - 2.0 * u)
