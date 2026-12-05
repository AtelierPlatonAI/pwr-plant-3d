"""Plan of the whole plant film v2 (pure Python + numpy + scipy, no bpy): one record per video frame (spec/story_plant_v2.md, Round 2).

Usage:
  python3 blender/plant/video_plan.py            writes out/video/plan.json, prints the camera checks
  python3 blender/plant/video_plan.py --quiet    only writes the plan
  python3 blender/plant/video_plan.py --report   also writes out/video/v2_camera_report.md (uses out/video/cam_walls.json when it exists)

Shots (see SHOTS). Three scales: A plant (whole plant, cut-away), B system (one circuit), C close (only where the hero is slow on screen).
Camera rows are keyed in video seconds per shot; a shot with `cut` starts a new camera segment (0.4 s crossfade from the previous one,
the plan then stores the previous camera as `alt`). The clock of each molecule is computed from the shots: inside a shot the hero moves
at a constant speed in frame heights per second (world speed / frame height), so the limits 0.15 (C) and 0.30 (B) hold by construction.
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
W, H = 2160, 2700
SENSOR_H = 36.0
ASPECT = W / H
G0 = -4.0                      # plant grade (plant.json site.grade_z)
NB = " "                  # no-break space (before units, thousands)
XFADE = 0.4                    # crossfade between camera segments (s)


def fr_num(x, nd=1):
    return f"{x:.{nd}f}"


def fr_int(x):
    return f"{int(round(x)):,}"


from tracks import Track, load_tracks  # noqa: E402
import flow as FL  # noqa: E402

TR = load_tracks()


# ---------------------------------------------------------------------------
# Camera rows
# ---------------------------------------------------------------------------
def R(t, tgt, az, el, dist, lens, shift=0.0, lead=0.0, dz=0.0, gain=1.4, cher=None, rk=0.07, off=(0.0, 0.0, 0.0)):
    return dict(t=t, tgt=tgt, az=az, el=el, dist=dist, lens=lens, shift=shift, lead=lead, dz=dz, gain=gain, cher=cher, rk=rk, off=off)


AER = (150.0, 60.0, G0 + 44.0)           # scale A: the whole plant fills at least 75 % of the frame width (520 m, lens 30)
A_DIST, A_LENS = 400.0, 30.0
W1_T = (40.0, 0.0, G0 + 20.0)             # wide1: plant core (the primary loop is only 12 m long)
W2_T = (80.0, -5.0, G0 + 20.0)            # wide2: reactor to turbine hall (secondary loop)
A_AZ = -118.0                       # plant in the lower part, tower far upper right: fills a portrait frame
FI = TR["m1"].pos(TR["m1"].events["fuel_insert"])
_RHO = math.radians(55.0)          # nuclear.py fuel.insert_rotation_deg
_P = 0.0125984
ROD_AXIS = np.asarray(FI) + np.array([math.cos(_RHO) * (-0.5 * _P) - math.sin(_RHO) * (-0.5 * _P), math.sin(_RHO) * (-0.5 * _P) + math.cos(_RHO) * (-0.5 * _P), 0.0])
H1 = TR["m1"].pos(TR["m1"].events["handoff_1"])
H2 = TR["m2"].pos(TR["m2"].events["handoff_2"])


# R8: objects between the camera and the hero in some shots (ghosted for the whole shot, see FilmFX.frame)
LP_INNER = ("lp_inner_casing", "lp_inner_casing.001", "lp_inner_casing.002")
LP_ROTORS = ("rotor_lp_a", "rotor_lp_b", "rotor_lp_c", "stator_vanes_lp_a", "stator_vanes_lp_b", "stator_vanes_lp_c")


def _seg_t(track, name, which="t_enter_s"):
    """Simulated time (s) at which the molecule enters (or leaves) a segment: the shot sim ranges come from the data, never from literals."""
    return float(next(sg for sg in TR[track].segments if sg["name"] == name)[which])


S_STEAMLINE = _seg_t("m2", "main_steam_line")               # end of the steam generator zone
S_HP0, S_HP1 = _seg_t("m2", "hp_turbine"), _seg_t("m2", "hp_turbine", "t_exit_s")
S_COND0 = _seg_t("m2", "condenser_shell")                   # the steam enters the condenser shell
S_H2 = float(TR["m2"].events["handoff_2"])                  # m2 becomes liquid and m3 takes over
S_EVAP = float(TR["m3"].events["evaporation"])              # m3 leaves the fill into the air
S_PLUME0 = _seg_t("m3", "plume")
S_FILL0 = _seg_t("m3", "tower_fill")
S_FILL2 = float(TR["m3"].t_at_s(TR["m3"].s_at(S_EVAP) + 0.62))      # 0.62 m of the exit path above the film
FILL_LAY = FL.fill_layout(TR)
FILL_TGT = (FILL_LAY["x_sheet"] + 0.32, FILL_LAY["y_c"], 8.45)            # camera target of the fill close-up: sheet on the left, gap in the middle
FILL_TGT2 = (FILL_LAY["x_sheet"] + 0.32, FILL_LAY["y_c"], 8.72)
HP_CTR = (75.35, 0.0, 12.62)
HP_VIEW = (76.3, 0.0, 12.62)         # hp camera target: the stage rows of the shot and the bare shaft end with the rotation cue
TOWER_AXIS = (330.0, 170.0)
WIND = math.radians(20.0)
TOWER_CENTER = (TOWER_AXIS[0] + 75.0 * math.cos(WIND), TOWER_AXIS[1] + 75.0 * math.sin(WIND), 150.0)
RELAY1_AZ = -62.0                # azimuth of the camera-to-scene direction of the hand-built relay 1 scene (plane normal = -dir)
RELAY2_EL = 32.0


def flow_rows(which, dur, az0, az1, el, dist, lens, w_t=0.0, n_t=0.0, step=0.8, t_off=0.0, el1=None, dist1=None, **kw):
    """Camera rows of a hand-built close-up: the target moves along the tube axis at the scene's camera speed (the camera tracks the flow, R1).
    t_off: scene time at the start of the shot (the chain relay 1 + boiling is one scene of 13.8 s); el1, dist1: end values (default: constant)."""
    lay = FL.flow_layout(which, TR)
    rows = []
    n = max(2, int(round(dur / step)) + 1)
    el1 = el if el1 is None else el1
    dist1 = dist if dist1 is None else dist1
    for i in range(n):
        t = dur * i / (n - 1)
        z = FL.ZC0 + FL.zoff(which, t_off + t)
        rows.append(R(t, tuple(float(x) for x in FL.lay_P(lay, w_t, n_t, z)), az0 + (az1 - az0) * t / dur, el + (el1 - el) * t / dur, dist + (dist1 - dist) * t / dur, lens, **kw))
    return rows


Z_SUB = 0.006                    # the subchannel target sits this far above the hero

# Film v4 (spec/story_plant_v4.md section 1): the reveal, then wide1 (primary lit, "we are here") with no cut, then the containment dive.
REVEAL_ROWS = [R(0.0, AER, A_AZ + 0, 20.0, A_DIST * 1.15, A_LENS), R(4.0, AER, A_AZ + 2, 24.0, A_DIST * 1.05, A_LENS), R(8.0, AER, A_AZ + 4, 27.0, A_DIST, A_LENS)]


def hermite_rows(prev_rows, dur, tgt, az, el, dist, lens=None, step=0.4):
    """Camera rows of a shot that continues the previous camera segment without a cut: cubic Hermite curves (target, azimuth, elevation, log distance)
    from the pose AND the velocity of the previous rows at their end, to the given pose at rest after `dur` s. The motion is continuous (no jump of
    position or speed at the join) and ends decelerating to a stop."""
    from scipy.interpolate import PchipInterpolator as _P
    ts = np.array([r["t"] for r in prev_rows], float)
    lens = prev_rows[-1]["lens"] if lens is None else lens
    comps0, vel0, comps1 = [], [], []
    for k in range(3):
        f = _P(ts, [r["tgt"][k] for r in prev_rows], extrapolate=False)
        comps0.append(float(f(ts[-1]))); vel0.append(float(f.derivative()(ts[-1]))); comps1.append(float(tgt[k]))
    for key in ("az", "el"):
        f = _P(ts, [r[key] for r in prev_rows], extrapolate=False)
        comps0.append(float(f(ts[-1]))); vel0.append(float(f.derivative()(ts[-1])))
    comps1 += [az, el]
    f = _P(ts, np.log([r["dist"] for r in prev_rows]), extrapolate=False)
    comps0.append(float(f(ts[-1]))); vel0.append(float(f.derivative()(ts[-1]))); comps1.append(math.log(dist))
    n = int(round(dur / step))
    rows = []
    for i in range(n + 1):
        u = i / n
        h00, h10, h01 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2
        v = [h00 * a + h10 * dur * b + h01 * c for a, b, c in zip(comps0, vel0, comps1)]
        rows.append(R(round(dur * u, 4), tuple(v[:3]), v[3], v[4], math.exp(v[5]), lens))
    return rows


# condenser camera (v4 section 5): the camera settles on the hotwell at 3.9 s of the shot (3.3 s with the hotwell in frame) and keeps the hero in frame
COND_Z1, COND_D1 = -7.2, 40.0

# the subchannel shot now starts 1.4 s earlier (the opening is 1.4 s shorter, prim_b1 is dropped): same hero speed as in v3 (0.4103 to 0.4112 in 4.4 s)
_SUB_V3 = (0.4103, 0.4112)
_L_SUB = TR["m1"].s_at(_SUB_V3[1]) - TR["m1"].s_at(_SUB_V3[0])
SUB_SIM = (round(float(TR["m1"].t_at_s(TR["m1"].s_at(_SUB_V3[0]) - _L_SUB * 1.4 / 4.4)), 6), _SUB_V3[1])

SHOTS = [
    dict(name="street", dur=3.4, scale="A", prof="ext", look=1.0, cut=False, fx=dict(kind="none"), rows=[
        R(0.0, (30.0, 1000.0, G0 + 1.7), -90, 0.0, 1340, 30, shift=0.14), R(3.4, (150.0, 1000.0, G0 + 1.7), -90, 0.0, 1340, 28, shift=0.14)]),
    dict(name="rise", dur=3.6, scale="A", prof="ext", look=1.0, cut=False, fx=dict(kind="none"), rows=[
        R(0.0, (150.0, 1000.0, G0 + 1.7), -90, 0.0, 1340, 28, shift=0.14), R(3.6, AER, A_AZ + 0, 20.0, A_DIST * 1.15, A_LENS)]),
    dict(name="reveal", dur=8.0, scale="A", prof="all", look=1.0, cut=False, fx=dict(kind="loops", active=None), rows=REVEAL_ROWS),
    dict(name="wide1", dur=3.6, scale="A", prof="all", look=1.0, cut=True, xf=0.0, hero="m1", sim=(0.405, 0.405), fx=dict(kind="loops", active="primary", keep_alpha=True, mix_t=(0.3, 1.3)),
         rows=hermite_rows(REVEAL_ROWS, 3.6, W1_T, A_AZ + 3, 28.0, 235.0)),
    dict(name="containment", dur=2.0, scale="B", prof="nuc", look=0.0, cut=True, xf=0.6, fx=dict(kind="none", world="contain"), rows=[
        R(0.0, (3.0, 0.0, 1.0), -46, 20.0, 42.0, 35, gain=1.6, rk=0.045, cher=0.32), R(2.0, (2.0, 0.0, 0.0), -50, 19.0, 38.0, 35, gain=1.6, rk=0.045, cher=0.32)]),
    dict(name="core_dolly", dur=3.0, scale="B", prof="nuc", look=0.0, cut=False, fx=dict(kind="none", world="contain"), rows=[
        R(0.0, (2.0, 0.0, 0.0), -50, 19.0, 38.0, 35, gain=1.6, rk=0.045, cher=0.32),
        R(3.0, (0.3, 0.0, -2.6), -70, 15.0, 22.0, 38, gain=1.5, rk=0.07, cher=0.3)]),
    dict(name="fuel_assembly", dur=2.6, scale="C", prof="nuc", look=0.0, cut=True, fx=dict(kind="fuelctx"), rows=[
        R(0.0, tuple(FI + np.array([0, 0, 0.03])), -62, 14.0, 0.9, 80, gain=1.0, cher=0.03),
        R(2.6, tuple(FI + np.array([0, 0, 0.004])), -56, 12.0, 0.50, 100, shift=-0.1, gain=1.0, cher=0.02)]),
    dict(name="fission", dur=2.6, scale="C", prof="nuc", look=0.0, cut=False, fx=dict(kind="fuelctx"), rows=[
        R(0.0, tuple(FI + np.array([0, 0, 0.004])), -56, 12.0, 0.50, 100, shift=-0.1, gain=1.0, cher=0.02),
        R(2.6, tuple(FI + np.array([0, 0, 0.004])), -54, 11.0, 0.44, 100, shift=-0.1, gain=1.0, cher=0.02)]),
    dict(name="fuel1d", dur=4.4, scale="C", prof="nuc", look=0.0, cut=True, fx=dict(kind="fuel1d"), rows=[
        R(0.0, tuple(ROD_AXIS + np.array([0, 0, -0.0505])), -62, 52.0, 0.060, 100, shift=-0.18, gain=1.0, cher=0.0),
        R(4.4, tuple(ROD_AXIS + np.array([0, 0, -0.0505])), -50, 50.0, 0.056, 100, shift=-0.18, gain=1.0, cher=0.0)]),
    dict(name="sub", dur=5.8, scale="C", prof="nuc", look=0.0, cut=True, xf=0.6, hero="m1", sim=SUB_SIM, hud=True, hud_fade=0.5, fx=dict(kind="sub", liquid=True), rows=[
        R(0.0, None, -20, 6.0, 0.22, 100, gain=1.0, rk=0.073, cher=0.02, dz=Z_SUB), R(5.8, None, -20, 6.0, 0.22, 100, gain=1.0, rk=0.073, cher=0.02, dz=Z_SUB)]),
    dict(name="cfd_vessel", dur=7.6, scale="C", prof="nuc", look=0.0, cut=True, hero="m1", sim=(0.4112, 2.305), hud=True, fx=dict(kind="cfd", zone="vessel"), rows=[
        R(0.0, (0.0, 0.0, -3.55), -70, 8.0, 11.8, 35, gain=1.5, rk=0.15, cher=0.05, shift=-0.03),
        R(7.6, (0.0, 0.0, -3.55), -24, 14.0, 11.8, 35, gain=1.5, rk=0.15, cher=0.05, shift=-0.03)]),
    dict(name="prim_b2", dur=7.2, scale="B", prof="nuc", look=0.0, cut=True, hero="m1", sim=(2.305, 4.3200), hud=True,
         fx=dict(kind="crowd", hero="m1", dens=1.0, pipe="hot_leg", ghost=("pump_motor", "pump_stand", "sg_head")), rows=[
        R(0.0, None, -80, 24.0, 20.0, 35, lead=1.5, gain=1.6, rk=0.07), R(3.0, None, -88, 26.0, 20.0, 35, lead=1.5, gain=1.6, rk=0.07),
        R(5.4, None, -100, 22.0, 17.0, 35, lead=1.0, gain=1.4, rk=0.07), R(7.2, None, -110, 18.0, 16.0, 35, lead=0.5, gain=1.4, rk=0.07)]),
    dict(name="relay1", dur=7.4, scale="C", prof="relay1", look=0.0, cut=True, hero="m1", sim=(4.3200, 4.3212), hud=True, handbuilt=True,
         fx=dict(kind="relay", which=4, liquid=True, tt_off=0.0), rows=flow_rows(4, 7.4, RELAY1_AZ + 12.0, RELAY1_AZ + 16.0, 9.0, 0.105, 62, w_t=0.0065, gain=0.8, rk=0.07)),
    # film v4 (spec 8a): relay 1 and the boiling are ONE continuous close-up (the new molecule is already at the outer wall when relay 1 ends, it boils there), then the wide shot
    dict(name="boil", dur=6.4, scale="C", prof="relay1", look=0.0, cut=False, hero="m2", sim=(0.0, 0.0), hud=True, handbuilt=True,
         fx=dict(kind="relay", which=4, liquid=True, tt_off=7.4, zc0=0.004), rows=flow_rows(4, 6.4, RELAY1_AZ + 16.0, RELAY1_AZ + 20.0, 9.0, 0.105, 62, w_t=0.0065, gain=0.8, rk=0.07, t_off=7.4, el1=8.0, dist1=0.12)),
    dict(name="wide2", dur=3.6, scale="A", prof="all", look=1.0, cut=True, hero="m2", sim=(0.0, 0.0), fx=dict(kind="loops", active="secondary"), rows=[
        R(0.0, W2_T, A_AZ + 0, 28.0, 340.0, A_LENS), R(3.6, W2_T, A_AZ + 3, 29.0, 300.0, A_LENS)]),
    dict(name="sec_b1", dur=5.4, scale="B", prof="inner", look=0.0, cut=True, hero="m2", sim=(0.0, S_STEAMLINE), hud=True,
         fx=dict(kind="crowd", hero="m2", dens=1.0, pipe="sg", liquid=True, ghost=("steam_line_loop1",)), rows=[
        R(0.0, None, -100, 16.0, 26.0, 35, lead=1.0, gain=1.8, rk=0.07), R(4.0, None, -109, 17.6, 26.0, 35, lead=3.0, gain=1.8, rk=0.07)]),     # fix round: the v3 framing (the SG large) holds for the whole caption on the separators and dryers (ends at 4.6 s), then one move to sec_b2
    dict(name="sec_b2", dur=7.2, scale="B", prof="inner", look=0.0, cut=False, follow_join=True, hero="m2", sim=(S_STEAMLINE, S_HP0), hud=True,
         fx=dict(kind="crowd", hero="m2", dens=0.33, pipe="steam", world="hall", loop="secondary", ghost=("operating_deck", "steam_line_loop1")), rows=[
        R(0.0, None, -106, 21.0, 34.0, 35, lead=4.0, gain=1.8, rk=0.06), R(5.2, None, -90, 42.0, 58.0, 35, lead=4.0, gain=1.6, rk=0.06),
        R(7.2, None, -92, 40.0, 56.0, 35, lead=3.0, gain=1.5, rk=0.06)]),
    dict(name="hp", dur=8.8, scale="C", prof="turb", look=0.0, cut=True, hero="m2", sim=(S_HP0, S_HP1), hud=True, fx=dict(kind="hp1d"), rows=[
        R(0.0, HP_VIEW, -90, 22.0, 10.4, 40, shift=0.05, gain=1.1, rk=0.2), R(8.8, HP_VIEW, -86, 22.0, 10.4, 40, shift=0.05, gain=1.1, rk=0.2)]),
    dict(name="sec_b3", dur=7.6, scale="B", prof="inner", look=0.0, cut=True, hero="m2", sim=(S_HP1, S_COND0), hud=True,
         fx=dict(kind="crowd", hero="m2", dens=0.5, pipe="turb", world="hall", loop="secondary"), rows=[
        R(0.0, None, -92, 52.0, 56.0, 35, lead=3.0, gain=1.4, rk=0.06), R(7.6, None, -88, 56.0, 105.0, 35, lead=3.0, gain=1.4, rk=0.06, off=(36.0, 0.0, 0.0))]),
    dict(name="generator", dur=4.8, scale="B", prof="inner", look=0.0, cut=False, hero="m2", sim=(S_COND0, S_COND0), hud=True,
         fx=dict(kind="crowd", hero="m2", dens=0.5, pipe="turb", world="hall", loop="secondary"), rows=[
        R(0.0, None, -88, 56.0, 105.0, 35, lead=3.0, gain=1.5, rk=0.06, off=(36.0, 0.0, 0.0)), R(4.8, None, -88, 58.0, 110.0, 35, gain=1.8, rk=0.06, off=(38.0, 0.0, 0.0))]),
    dict(name="condenser", gfade="full", dur=7.2, clock_w=lambda tt: 1.0 - 0.85 * smoothstep((tt - 2.1) / 1.3), scale="B", prof="inner", look=0.0, cut=True, hero="m2", sim=(S_COND0, S_H2 - 0.0008), hud=True,
         fx=dict(kind="crowd", hero="m2", dens=0.5, pipe="cond", world="cond", loop="secondary", cond=True, ghost=LP_INNER, hide=("condenser_tubes", "detail_condenser_tubes", "detail_tube_water", "detail_condensate_film", "detail_droplets")), rows=[
        R(0.0, (89.8, 0.0, 0.0), -70, 8.0, 32.0, 35, gain=2.4, rk=0.12), R(1.0, (89.8, 0.0, 0.0), -70, 8.0, 31.0, 35, gain=2.4, rk=0.12),
        R(2.2, (89.8, 0.0, -3.5), -70, 8.0, 34.0, 35, gain=2.5, rk=0.12), R(3.9, (89.8, 0.0, COND_Z1), -70, 9.0, COND_D1, 35, gain=2.5, rk=0.12),
        R(7.2, (89.8, 0.0, COND_Z1 - 0.3), -70, 9.0, COND_D1 + 0.5, 35, gain=2.5, rk=0.12)]),
    dict(name="relay2", dur=7.0, scale="C", prof="relay2", look=0.0, cut=True, hero="m2", sim=(S_H2 - 0.0008, S_H2), hud=True, handbuilt=True,
         fx=dict(kind="relay", which=2, liquid=True), rows=flow_rows(2, 7.0, -14.0, -10.0, RELAY2_EL, 0.105, 62, w_t=-0.0065, gain=0.8, rk=0.07)),
    dict(name="wide3", dur=4.2, scale="A", prof="all", look=1.0, cut=True, hero="m3", sim=(0.0, 0.0), fx=dict(kind="loops", active="cooling"), rows=[
        R(0.0, AER, A_AZ + 0, 28.0, A_DIST, A_LENS), R(4.2, AER, A_AZ + 3, 29.0, A_DIST * 0.96, A_LENS)]),
    dict(name="cool_b1", dur=9.2, scale="B", prof="tower", look=0.3, cut=True, hero="m3", sim=(0.0, 161.0), hud=True, gfade="full",
         fx=dict(kind="crowd", hero="m3", dens=1.0, pipe="cw", world="cond", loop="cooling", ghost=LP_INNER + LP_ROTORS + ("tower_mains_laterals", "tower_risers", "detail_condenser_tubes"), hide=("tower_rain", "tower_foam")), rows=[
        R(0.0, None, -32, 42.0, 72.0, 35, gain=1.8, rk=0.07), R(5.0, None, -75, 40.0, 230.0, 35, lead=20.0, gain=1.6, rk=0.07),
        R(9.2, None, -75, 40.0, 260.0, 35, lead=25.0, gain=1.6, rk=0.07)]),
    dict(name="fill", dur=2.8, scale="B", prof="fill", look=0.17, cut=True, hero="m3", sim=(161.0, S_EVAP), hud=True, ffade=True,
         fx=dict(kind="crowd", hero="m3", dens=1.0, pipe="fill", world="fillz", fillfilm=True), rows=[
        R(0.0, FILL_TGT, -90, 0.0, 4.9, 85, gain=4.0, rk=0.07), R(2.8, FILL_TGT, -90, 0.0, 4.9, 85, gain=4.0, rk=0.07)]),
    dict(name="fill2", dur=1.4, scale="B", prof="fill", look=0.17, cut=True, hero="m3", sim=(S_EVAP, S_FILL2), hud=True,
         fx=dict(kind="crowd", hero="m3", dens=1.0, pipe="fill", world="fillz", fillfilm=True), rows=[
        R(0.0, FILL_TGT, -90, 0.0, 4.9, 85, gain=4.0, rk=0.07), R(1.4, FILL_TGT2, -90, 0.0, 4.9, 85, gain=4.0, rk=0.07)]),
    dict(name="cfd_tower", dur=7.6, scale="C", prof="tower", look=1.0, cut=True, hero="m3", sim=(S_EVAP, S_PLUME0), hud=True, fx=dict(kind="cfd", zone="tower"), rows=[
        R(0.0, TOWER_CENTER, -80.0, 24.0, 440.0, 35, rk=0.07), R(7.6, TOWER_CENTER, -112.0, 28.0, 440.0, 35, rk=0.07)]),
    dict(name="cool_b2", dur=5.0, scale="B", prof="plume", look=1.0, cut=True, hero="m3", sim=(S_PLUME0, 290.0), hud=True,
         fx=dict(kind="crowd", hero="m3", dens=0.4, pipe="plume", loop="cooling"), rows=[
        R(0.0, None, -70, 18.0, 480.0, 35, lead=40.0, gain=1.6, rk=0.07), R(5.0, None, -75, 16.0, 640.0, 35, lead=60.0, gain=1.6, rk=0.07)]),
    dict(name="final", dur=10.4, scale="A", prof="all", look=1.0, cut=True, fx=dict(kind="loops", active=None, lap=True), end=True, rows=[
        R(0.0, (230.0, 100.0, G0 + 70.0), A_AZ + 0, 22.0, 520, 30), R(4.0, AER, A_AZ + 2, 24.0, A_DIST, A_LENS), R(10.4, AER, A_AZ + 6, 26.0, A_DIST * 0.97, A_LENS)]),
]
t_ = 0.0
for s_ in SHOTS:
    s_["t0"] = round(t_, 4)
    t_ += s_["dur"]
    s_["t1"] = round(t_, 4)
    for r_ in s_["rows"]:
        r_["t"] = round(r_["t"] + s_["t0"], 4)
T_TOTAL = round(t_, 4)
N_FRAMES = int(round(T_TOTAL * FPS))
SHOT_BY_NAME = {s["name"]: s for s in SHOTS}


def shot_at(t):
    for s in SHOTS:
        if s["t0"] <= t < s["t1"]:
            return s
    return SHOTS[-1]


SEGMENTS = []
for s_ in SHOTS:
    if s_.get("cut", True) or not SEGMENTS:
        SEGMENTS.append(dict(t0=s_["t0"], shots=[s_], rows=[]))
    else:
        SEGMENTS[-1]["shots"].append(s_)
    s_["seg"] = len(SEGMENTS) - 1
    for r_ in s_["rows"]:
        if SEGMENTS[-1]["rows"] and abs(SEGMENTS[-1]["rows"][-1]["t"] - r_["t"]) < 1e-6:
            SEGMENTS[-1]["rows"][-1] = r_            # shared boundary row: the later shot wins
        else:
            SEGMENTS[-1]["rows"].append(r_)
for sg_ in SEGMENTS:
    sg_["t1"] = sg_["shots"][-1]["t1"]
    sg_["xf"] = float(sg_["shots"][0].get("xf", XFADE))             # crossfade from the previous segment (s); 0 = a join without cut (same camera at the boundary)


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, a, b):
    return smoothstep((t - a) / (b - a))


def pchip(xs, ys):
    f = PchipInterpolator(xs, ys, extrapolate=False)
    lo, hi = xs[0], xs[-1]
    return lambda x: f(np.clip(x, lo, hi))


def sph(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.cos(a), math.sin(a) * math.cos(e), math.sin(e)])


def gsmooth(a, sigma):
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


def _rows_curves(rows):
    if len(rows) < 2:
        rows = [rows[0], dict(rows[0], t=rows[0]["t"] + 1e-3)]
    ts = [r["t"] for r in rows]
    return rows, ts


def _seg_dist_lens(seg):
    rows, ts = _rows_curves(seg["rows"])
    return pchip(ts, np.log([r["dist"] for r in rows])), pchip(ts, np.log([r["lens"] for r in rows]))


_DL = [_seg_dist_lens(s) for s in SEGMENTS]


def kdist_lens(t):
    s = shot_at(t)
    d, l = _DL[s["seg"]]
    return float(math.exp(d(t))), float(math.exp(l(t)))


def frame_height(t):
    d, l = kdist_lens(t)
    return d * SENSOR_H / l


# ---------------------------------------------------------------------------
# Clocks: inside a shot the hero moves at a constant screen speed (frame heights / s)
# ---------------------------------------------------------------------------
def build_clock():
    pts = {k: [] for k in TR}
    speed = {}
    for s in SHOTS:
        h = s.get("hero")
        if not h:
            continue
        tr = TR[h]
        s0, s1 = s["sim"]
        t0, t1 = s["t0"], s["t1"]
        if abs(tr.s_at(s1) - tr.s_at(s0)) < 1e-9:
            pts[h] += [(s0, t0), (s0, t1)]
            speed[s["name"]] = 0.0
            continue
        ts = np.linspace(t0, t1, max(25, int(round((t1 - t0) * FPS)) + 1))
        Hh = np.array([frame_height(min(t, t1 - 1e-6)) * (s["clock_w"](t - t0) if s.get("clock_w") else 1.0) for t in ts])
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (Hh[1:] + Hh[:-1]) * np.diff(ts))])
        L = tr.s_at(s1) - tr.s_at(s0)
        arc = tr.s_at(s0) + L * cum / cum[-1]
        speed[s["name"]] = L / cum[-1]
        for a, t in zip(arc, ts):
            pts[h].append((tr.t_at_s(a), t))
    out = {}
    for h, p in pts.items():
        if not p:
            continue
        p.sort(key=lambda x: x[1])
        ded = []
        for sim, t in p:
            if ded and abs(t - ded[-1][1]) < 1e-9:
                continue
            ded.append((sim, t))
        for i in range(1, len(ded)):
            if ded[i][0] < ded[i - 1][0]:
                ded[i] = (ded[i - 1][0], ded[i][1])
        out[h] = ded
    return out, speed


CLOCK_PTS, SHOT_SCREEN_SPEED = build_clock()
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


FOLLOW_RANGES = []
for _s in SHOTS:
    if _s.get("hero") and any(r["tgt"] is None for r in _s["rows"]):
        if _s.get("follow_join") and FOLLOW_RANGES and FOLLOW_RANGES[-1][2] == _s["hero"] and abs(FOLLOW_RANGES[-1][1] - _s["t0"]) < 1e-6:
            # fix round (follow_join): a shot that continues the previous one without a cut shares its follow series (one smoothing, no jump of the aim point at the join:
            # with one series per shot the camera jumped by 6 m in one frame at 76.6 s)
            FOLLOW_RANGES[-1] = (FOLLOW_RANGES[-1][0], _s["t1"], _s["hero"])
        else:
            FOLLOW_RANGES.append((_s["t0"], _s["t1"], _s["hero"]))
MOL_WINDOWS = [("m1", SHOT_BY_NAME["wide1"]["t0"] + 0.3, SHOT_BY_NAME["wide1"]["t1"] - 0.1, 0.3),          # v4: the beacon of the primary hero in wide1 (right after the reveal)
               ("m1", SHOT_BY_NAME["sub"]["t0"], SHOT_BY_NAME["relay1"]["t1"] - 0.2, 0.3),
               ("m2", SHOT_BY_NAME["relay1"]["t0"] + FL.FlowTimeline.HERO_BORN[0], SHOT_BY_NAME["relay2"]["t1"] - 0.2, 0.3),
               ("m3", SHOT_BY_NAME["relay2"]["t0"] + FL.FlowTimeline.HERO_BORN[0], SHOT_BY_NAME["cool_b2"]["t1"], 0.3)]

# ---------------------------------------------------------------------------
# Film v3: world size of the molecule per zone (R3) and agitation channels (R5)
# ---------------------------------------------------------------------------
SEG_NAMES = {k: [sg["name"] for sg in v.segments] for k, v in TR.items()}


def zone_R_series(name, max_step=0.015):
    """Oxygen radius (m) of the hero and of its crowd at every frame: the table value of the segment the hero is in, smoothed in log so that
    |dR|/R <= max_step per frame (a transition between two zones lasts at least 1.5 s)."""
    tr = TR[name]
    lr = np.zeros(N_FRAMES)
    for f in range(N_FRAMES):
        sim = sim_of_video(name, f / FPS) if name in _CLK else 0.0
        seg = SEG_NAMES[name][tr.seg_at(sim)]
        if name == "m3" and seg == "tower_air" and sim < 173.0:
            seg = "tower_fill_exit"          # the first metres of the air above the film keep the size of the fill close-up
        lr[f] = math.log(FL.ZONE_R[name][seg])
    sig = 0.5 * FPS
    while True:
        sm = gsmooth(lr[:, None], sig)[:, 0]
        if np.max(np.abs(np.diff(sm))) <= max_step or sig > 8 * FPS:
            break
        sig *= 1.25
    return np.exp(sm)


R_SERIES = {k: zone_R_series(k) for k in TR}

# agitation scales: water temperature (degC) that maps to a = 0 and a = 1 in each scene
AG_RANGE = {"m1": (230.0, 330.0), "m2": (40.0, 285.0), "m3": (20.0, 43.0)}
AG_SHOT = {"sub": (290.0, 340.0), "fuel_assembly": (290.0, 340.0), "fission": (290.0, 340.0), "relay1": (230.0, 327.0), "relay2": (27.0, 43.0),
           "fill": (20.0, 43.0), "fill2": (20.0, 43.0), "cfd_tower": (20.0, 43.0), "cool_b2": (20.0, 43.0)}


def ag_range(shot):
    return AG_SHOT.get(shot["name"], AG_RANGE.get(shot.get("hero"), (20.0, 330.0)))


def hero_agit(shot, t):
    """Agitation level of the hero (and of the crowd that shares its temperature) at video time t."""
    h = shot.get("hero")
    if not h:
        return 0.0
    lo, hi = ag_range(shot)
    return FL.agit_level(TR[h].temp_at(sim_of_video(h, t)), lo, hi)


def build_ag_tables():
    """Per shot with a hero: tables (a, jiggle phase, tumble phase) over all frames of the film (a held outside the shot)."""
    out = {}
    for s in SHOTS:
        if not s.get("hero") or s["fx"]["kind"] not in ("crowd", "sub", "cfd", "fuelctx"):
            continue
        a = np.array([hero_agit(s, min(max(f / FPS, s["t0"]), s["t1"])) for f in range(N_FRAMES)])
        out[s["name"]] = FL.agit_tables(a, FPS)
    return out


AG_TABLES = build_ag_tables()


def shot_window(s):
    """Half window (s of simulated time) of the crowd of a track follow: about 1.15 frame heights of track at the median hero speed."""
    h = s["hero"]
    tr = TR[h]
    fa, fb = int(round(s["t0"] * FPS)), int(round(s["t1"] * FPS))
    fhm = max(frame_height(f / FPS) for f in range(fa, fb, 3))
    sp = np.array([float(np.interp(sim_of_video(h, f / FPS), tr.t, tr.speed)) for f in range(fa, fb, 3)])
    return 1.15 * fhm / max(float(np.median(sp)), 1e-3)

SHOT_WT = {s_["name"]: shot_window(s_) for s_ in SHOTS if s_.get("hero") and s_["fx"]["kind"] == "crowd"}

LAP_T0 = SHOT_BY_NAME["final"]["t0"] + 0.6
LEASH = 0.20


def leash(P, aim, f0):
    out = aim.copy()
    for i in range(len(P)):
        d, lens = kdist_lens((f0 + i) / FPS)
        lim = LEASH * d * (SENSOR_H / 2.0) / lens * ASPECT
        off = P[i] - aim[i]
        n = float(np.linalg.norm(off))
        if n > lim:
            out[i] = P[i] - off / n * lim
    return gsmooth(out, 0.05 * FPS)


def follow_series():
    out = []
    for t0, t1, name in FOLLOW_RANGES:
        pad = 2.0
        f0, f1 = int(math.floor((t0 - pad) * FPS)), int(math.ceil((t1 + pad) * FPS))
        fr = np.arange(f0, f1 + 1)
        P = np.array([TR[name].pos(sim_of_video(name, min(max(f / FPS, t0), t1))) for f in fr])      # hold outside the shot: no pull from the next shot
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
    for s in FOLLOW:
        if s["t0"] <= f / FPS < s["t1"]:
            i = f - s["f0"]
            return s["aim"][i], s["base"][i], s["head"][i]
    best = min(FOLLOW, key=lambda s: min(abs(f / FPS - s["t0"]), abs(f / FPS - s["t1"])))
    i = min(max(f - best["f0"], 0), len(best["aim"]) - 1)
    return best["aim"][i], best["base"][i], best["head"][i]


def camera_curves(rows):
    rows, ts = _rows_curves(rows)
    ts = np.array(ts)
    cur = {k: pchip(ts, np.array([r[k] for r in rows], float)) for k in ("az", "el", "shift", "lead", "dz", "gain")}
    cur["off"] = [pchip(ts, np.array([r["off"][k] for r in rows], float)) for k in range(3)]
    cur["dist"] = pchip(ts, np.log([r["dist"] for r in rows]))
    cur["lens"] = pchip(ts, np.log([r["lens"] for r in rows]))
    cur["w"] = pchip(ts, np.array([1.0 if r["tgt"] is None else 0.0 for r in rows]))
    fixed = []
    for r in rows:
        if r["tgt"] is not None:
            fixed.append(np.array(r["tgt"], float))
        else:
            aim, _b, head = follow_at(int(round(r["t"] * FPS)))
            fixed.append(aim + head * r["lead"] + np.array([0, 0, r["dz"]]) + np.array(r["off"], float))
    fixed = np.array(fixed)
    cur["fixed"] = [pchip(ts, fixed[:, k]) for k in range(3)]
    ch, last = [], 0.32
    for r in rows:
        last = r["cher"] if r["cher"] is not None else last
        ch.append(last)
    cur["cher"] = pchip(ts, np.array(ch))
    cur["rk"] = pchip(ts, np.array([r["rk"] for r in rows], float))
    return cur


CUR = [camera_curves(sg["rows"]) for sg in SEGMENTS]
ADJUST = {}


def load_adjust():
    global ADJUST
    if "--no-adjust" not in sys.argv:
        for nm in ("cam_adjust.json", "cam_adjust_m1.json", "cam_adjust_m2.json", "cam_adjust_m3.json"):
            path = os.path.join(ROOT, "out", "video", nm)
            if os.path.exists(path):
                ADJUST.update({int(k): v for k, v in json.load(open(path)).items()})
    if ADJUST:
        ks = sorted(ADJUST)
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


def camera_pose(f, seg):
    t = f / FPS
    c = CUR[seg]
    az, el, dist = float(c["az"](t)), float(c["el"](t)), float(math.exp(c["dist"](t)))
    lens, shift = float(math.exp(c["lens"](t))), float(c["shift"](t))
    w = float(np.clip(c["w"](t), 0.0, 1.0))
    X = np.array([float(g(t)) for g in c["fixed"]])
    aim, base, head = follow_at(f)
    lead_cap = 0.22 * dist * (SENSOR_H / 2.0) / lens * ASPECT
    off = head * min(float(c["lead"](t)), lead_cap) + np.array([0, 0, float(c["dz"](t))]) + np.array([float(g(t)) for g in c["off"]])
    on = float(np.linalg.norm(off))
    if on > 2.0 * lead_cap:
        off = off * (2.0 * lead_cap / on)
    tgt = w * (aim + off) + (1 - w) * X
    pos_t = w * (base + off) + (1 - w) * X
    a = ADJUST.get(f)
    az_eff, el_eff, dist_eff = az, el, dist
    if a is not None:
        az_eff, el_eff, dist_eff = az + a[0] * w, min(max(el + a[1] * w, -5.0), 80.0), dist * (1 + (a[2] - 1) * w)
    pos = pos_t + sph(az_eff, el_eff) * dist_eff
    return pos, tgt, lens, shift, dist, dict(az=az, el=el, dist=dist, pos_t=pos_t)


def project(pos, tgt, lens, shift, p):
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
# Texts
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
    pw = sec["cycle"].get("powers_mw", {})
    th = ter["headline"]
    seg0 = ter["segments"][0]
    return dict(
        hp_shaft=pw.get("hp_shaft", 459.0), lp_shaft=pw.get("lp_shaft", 852.0), t_reheat=pc["after_second_reheater"]["t_c"],
        ratio=1.013 / (pc["lp_exhaust"]["p_pa"] / 1e5),
        m1_handoff_T=TR["m1"].temp_at(TR["m1"].events["handoff_1"]), m2_in_T=sec["sg"]["t_c"][0], m2_cond_T=TR["m2"].temp_at(TR["m2"].events["handoff_2"]),
        cw_in_T=th["cw_outlet_temperature_c"] - th["cw_temperature_rise_k"], m3_start_T=seg0["t_in_c"],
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
SIMULATED = "Simulated: 1D models (fuel rod, loops, turbines, condenser, cooling water) · 3D CFD (reactor vessel, cooling tower)"


def _c(key, text, shot, a, b, size=40):
    """Caption relative to a shot (a, b offsets in s; b < 0 counts from the shot end)."""
    s = SHOT_BY_NAME[shot]
    return (key, text, round(s["t0"] + a, 3), round(s["t0"] + (b if b >= 0 else s["dur"] + b), 3), size)


def t_in(shot, sim):
    """Shot-relative time (s) at which the hero of the shot reaches simulated time sim."""
    s = SHOT_BY_NAME[shot]
    ts = np.arange(s["t0"], s["t1"], 1.0 / FPS)
    ss = np.array([sim_of_video(s["hero"], t) for t in ts])
    return float(ts[int(np.argmin(np.abs(ss - sim)))] - s["t0"])


def half_up(x):
    return f"{int(math.floor(x + 0.5)):,}"


T_SEP0, T_SEP1 = t_in("sec_b1", 2.3) - 0.2, t_in("sec_b1", 4.0) + 0.3
T_MSR0, T_LP0 = t_in("sec_b3", 8.3), t_in("sec_b3", 11.91)
CAPTIONS = [
    ("title", TITLE, 0.3, 3.0, 52),
    ("subtitle", SUBTITLE, 3.2, 6.6, 36),
    _c("fuel1", "The fuel: uranium oxide pellets, in 51,000 rods", "fuel_assembly", 0.0, 2.45),
    _c("fuel2", "A neutron splits a uranium-235 nucleus: the two fragments slow down in the pellet and heat it", "fission", 0.0, 2.6, 33),
    _c("fuel3", f"{fr_int(NUM['centre'])}{NB}°C at the center of the pellet, {fr_int(NUM['gaine'])}{NB}°C at the surface of the rod", "fuel1d", 0.1, -0.1),
    _c("p0", "Primary circuit", "wide1", 0.2, -0.3, 44),
    _c("m1", "Let's follow this water molecule", "sub", 0.7, 3.2),
    _c("p1", "Primary circuit: 155" + NB + "bar, the water never boils", "cfd_vessel", 0.2, 2.6),
    _c("p2", f"{fr_int(NUM['t_hot'])}{NB}°C at the core outlet", "cfd_vessel", 4.2, 6.9),
    _c("relay1", "Heat is molecular agitation: it crosses the tube wall, the water stays on its side.", "relay1", 0.2, 3.7),
    _c("m2", "Now we follow another water molecule, on the other side", "relay1", 4.0, 7.2),
    _c("p3", "Secondary circuit", "wide2", 0.2, -0.3, 44),
    _c("s1", f"Here the water boils at {fr_int(NUM['t_sat'])}{NB}°C and becomes steam", "boil", 0.4, -0.3),
    _c("sep", "Separators and dryers: only dry steam goes up", "sec_b1", T_SEP0, T_SEP1),
    _c("s2", f"{fr_int(NUM['v_steam'])}{NB}m/s toward the turbine hall", "sec_b2", 3.0, 5.5),
    _c("s3", "High-pressure turbine: the steam pushes the blades and spins the shaft", "hp", 0.2, 4.4),
    _c("s3b", f"Heat becomes motion here: {fr_int(NUM['hp_shaft'])}{NB}MW on the shaft, crossed in {fr_num(NUM['t_hp'], 3)}{NB}s", "hp", 4.8, -0.2),
    _c("s4", f"Moisture separator reheater: the droplets are removed, the steam is reheated to {half_up(NUM['t_reheat'])}{NB}°C", "sec_b3", T_MSR0 - 0.4, T_MSR0 + 2.6),
    _c("s5", f"Low-pressure turbines: {fr_int(NUM['lp_shaft'])}{NB}MW more", "sec_b3", T_LP0 - 1.0, SHOT_BY_NAME["sec_b3"]["dur"] + 0.3),
    _c("s5b", f"The steam leaves at {fr_num(NUM['p_cond'], 3)}{NB}bar, {half_up(NUM['ratio'])}{NB}times below atmospheric pressure", "generator", 0.1, 2.5),
    _c("s6", f"{fr_int(NUM['gross'])}{NB}MW of electricity", "generator", 2.7, -0.1),
    _c("cond", "Condenser: thousands of tubes carry cold water. The steam touches them.", "condenser", 0.3, -0.3),
    _c("relay2", "The steam turns back into liquid water on a cold tube, and heats the cooling water inside it.", "relay2", 0.2, 3.7),
    _c("m3", "A third molecule we follow, in the cooling water", "relay2", 4.0, 6.8),
    _c("p4", "Cooling circuit", "wide3", 0.2, -0.3, 44),
    _c("k1", f"{fr_num(NUM['t_pipe'])}{NB}min of piping to the tower", "cool_b1", 3.0, 5.5),
    ("k2", f"{fr_num(NUM['evap'])}% of the water evaporates, this molecule with it. The rest stays in the cooling circuit.", round(SHOT_BY_NAME["fill"]["t0"] + 0.3, 3),
     round(SHOT_BY_NAME["fill2"]["t1"] - 0.3, 3), 40),
    _c("k3", "The warm air rises by itself: no fans, just natural draft", "cfd_tower", 0.2, 2.8, 36),
    _c("k4", "The white plume is this vapor turning back into droplets. Not smoke.", "cool_b2", 0.1, 4.7, 36),
]
LABELS = [
    ("primary", "Primary circuit", 8.3, 10.5, (22.0, -14.0, G0), 22.0),
    ("secondary", "Secondary circuit", 10.7, 12.9, (115.0, -24.0, G0), 25.0),
    ("tertiary", "Cooling circuit", 13.1, 14.9, (330.0, 120.0, G0), 45.0),
]
LOOP_DRAW_END = {"tertiary": 15.3}          # the cooling loop keeps its v3 drawing time although its label ends earlier (the 3D frames stay as they were)


def seg_mid(name, seg, f=0.5):
    tr = TR[name]
    sg = next(s_ for s_ in tr.segments if s_["name"] == seg)
    return np.asarray(tr.pos(sg["t_enter_s"] + f * (sg["t_exit_s"] - sg["t_enter_s"])))


def _lay_tip(which, w, n, dz, track=True):
    """Tip of a leader inside a close-up, in the flow frame (moves with the camera when track is True)."""
    lay = FL.flow_layout(which, TR)
    cf = FL.FlowTimeline.CFOL[which] * FL.FlowTimeline.V0[which] if track else 0.0
    return lambda tt: FL.lay_P(lay, w, n, FL.ZC0 + cf * tt + dz)


_L1, _L2, _L3 = FL.flow_layout(1, TR), FL.flow_layout(2, TR), FL.flow_layout(3, TR)
# Region labels with a leader ending in a dot inside the region (R6): key, text, shot, a, b (shot-relative s), circuit colour, tip(tt), dx, dy (px at 1080, text offset from the dot)
LEADERS = [
    dict(key="r1_in", text="Primary water, inside the tube", shot="relay1", a=0.3, b=3.9, col="primary", tip=lambda tt: _hero_old1(tt), dx=-40, dy=-110),
    dict(key="r1_out", text="Secondary water, outside", shot="relay1", a=0.3, b=3.9, col="secondary", tip=_lay_tip(1, _L1["gap_c"] + 0.004, 0.004, -0.006), dx=-30, dy=110),
    dict(key="b_liq", text="liquid water", shot="boil", a=1.8, b=5.6, col="secondary", tip=lambda tt: _boil_liquid(tt), dx=90, dy=60),
    dict(key="b_vap", text="steam", shot="boil", a=1.8, b=5.6, col="secondary", tip=lambda tt: _boil_steam(tt), dx=90, dy=-60),
    dict(key="r2_in", text="Cooling water, inside the tube", shot="relay2", a=0.3, b=3.9, col="cooling", tip=lambda tt: _liq_in2(tt), dx=-40, dy=-110),
    dict(key="r2_out", text="Steam, outside", shot="relay2", a=0.9, b=3.9, col="secondary", tip=lambda tt: _STEAM2(tt), dx=30, dy=110),
    dict(key="sg", text="Steam generator: the primary heat boils the secondary water", shot="sec_b1", a=0.1, b=2.0, col="secondary", tip=lambda tt: np.asarray(seg_mid("m2", "sg_bundle", 0.5)), dx=-95, dy=-120),
    dict(key="gen", text="Generator", shot="generator", a=0.1, b=4.6, col="secondary", tip=lambda tt: np.array([148.0, 0.0, 9.0]), dx=-50, dy=-130),
    dict(key="cond_steam", text="steam from the turbine", shot="condenser", a=0.4, b=2.6, col="secondary", tip=lambda tt: np.asarray(COND_TIPS["steam"]), dx=120, dy=-150),
    dict(key="cond_tubes", text="cold water tubes", shot="condenser", a=2.6, b=4.3, col="cooling", tip=lambda tt: np.asarray(COND_TIPS["tubes"]), dx=-120, dy=-60),
    dict(key="cond_liq", text="liquid water", shot="condenser", a=4.3, b=7.2, col="secondary", tip=lambda tt: np.asarray(COND_TIPS["liquid"]), dx=120, dy=90),
    dict(key="fill_film", text="water film flowing down", shot="fill", a=0.2, b=2.4, col="cooling", tip=lambda tt: np.array([FILL_LAY["x_front"], FILL_LAY["y_c"] + 0.05, 8.15]), dx=150, dy=60),
    dict(key="fill_air", text="air rising", shot="fill", a=0.8, b=2.7, col="cooling", tip=lambda tt: np.array([FILL_LAY["x_gap"], FILL_LAY["y_c"] + 0.02, 8.75]), dx=70, dy=-70),
    dict(key="tower", text="Cooling tower", shot="wide3", a=0.8, b=4.0, col="cooling", tip=lambda tt: np.asarray(TOWER_CENTER) * np.array([1, 1, 0.55]), dx=-130, dy=-60),
]
def _cond_tube_tip():
    """A tube of the east bank, near the middle of the bank: the dot of the label 'cold water tubes' sits on the water of this tube."""
    xs, zs = FL.condenser_lattice(FL.COND_SYM_OD)
    c = FL.COND
    i = int(np.argmin((xs - (c["xc"] + c["lane"] / 2 + 2.3)) ** 2 + (zs - (c["bundle_top"] - 1.4)) ** 2))
    return (float(xs[i]), c["ycut"] + 0.32, float(zs[i]))


COND_TIPS = dict(steam=(90.0, -0.5, -0.8), tubes=_cond_tube_tip(), liquid=(90.0, 0.0, -14.3))
LEADER_FADE = 0.4

END_T0 = SHOT_BY_NAME["final"]["t0"] + 1.4
END = [f"One loop: primary {fr_num(NUM['T1'], 0)}{NB}s · secondary {fr_num(NUM['T2'])}{NB}min · cooling {fr_num(NUM['T3'], 0)}{NB}min",
       "Out of 3 units of heat, " + str(max(1, round(3 * NUM["heat_out"] / NUM["heat_in"]))) + " becomes electricity"]
HUD_NAMES = {"m1": "Primary circuit", "m2": "Secondary circuit", "m3": "Cooling circuit"}
PLACE_EN = {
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
PLACE = {k: {i: PLACE_EN.get(s["label_fr"], s["label_fr"]) for i, s in enumerate(v.segments)} for k, v in TR.items()}
FISSION_SHOT = "fission"
KEY_STILLS = {f"t{int(t):03d}": float(t) for t in np.arange(1.0, T_TOTAL, 2.0)}      # one frame every 2 s (review package)
ROLL_MAX = 0.0          # the 90 deg roll of the fission shot spun the image at ~100 deg/s (limit 20 deg/s): the rod stays vertical
M2_BIRTH = (SHOT_BY_NAME["relay1"]["t0"] + FL.FlowTimeline.HERO_BORN[0], SHOT_BY_NAME["relay1"]["t0"] + FL.FlowTimeline.HERO_BORN[1])
M3_BIRTH = (SHOT_BY_NAME["relay2"]["t0"] + FL.FlowTimeline.HERO_BORN[0], SHOT_BY_NAME["relay2"]["t0"] + FL.FlowTimeline.HERO_BORN[1])
REVEAL = {"nuclear": (7.0, 8.8), "turbine": (9.3, 11.0), "site": (11.2, 12.8)}
LIGHT_UP = {"nuclear": (8.2, 9.5), "turbine": (10.4, 11.5), "site": (12.2, 13.2)}
LINK_ALL_AT = 15.0
RT_OFF = {"nuc", "inner", "turb", "tower", "plume", "fill", "relay1", "relay2"}
GROUND_WIN = (SHOT_BY_NAME["cool_b1"]["t0"] + 0.4, SHOT_BY_NAME["cool_b1"]["t1"] - 1.8)
RPM_HZ = 30.0
NICE = [2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 5000, 10000]


def nice(x):
    return min(NICE, key=lambda v: abs(math.log(v / x)))


def hud_owner(f):
    s = shot_at(f / FPS)
    return s.get("hero") if s.get("hud") else None


def hud_frames(owner):
    out, last = [], None
    for f in range(N_FRAMES):
        name = owner[f]
        t = f / FPS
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


def rotor_rate(t):
    if shot_at(t)["name"] in ("hp", "sec_b3", "sec_b2"):
        return max(rate_of_video("m2", t), 24.0)
    return 60.0


def rotor_angles():
    t = np.arange(N_FRAMES) / FPS
    om = np.array([2 * math.pi * RPM_HZ / rotor_rate(x) for x in t])
    return np.concatenate([[0.0], np.cumsum(om[:-1] / FPS)])


ROT = rotor_angles()


def mol_window(name, t):
    return max([min(ramp(t, a, a + fade), 1.0 - ramp(t, b - fade, b)) for n, a, b, fade in MOL_WINDOWS if n == name] + [0.0])


def mol_states(t):
    out = []
    for name in dict.fromkeys(w[0] for w in MOL_WINDOWS):
        vis = mol_window(name, t)
        if vis > 0:
            birth = {"m2": M2_BIRTH, "m3": M3_BIRTH}.get(name)
            out.append(dict(id=name, sim=round(sim_of_video(name, t), 5), vis=round(vis, 4), born=round(ramp(t, *birth), 4) if birth else 1.0))
    if t >= LAP_T0 - 0.5:
        u = max(t - LAP_T0, 0.0) / (T_TOTAL - LAP_T0)
        fade = ramp(t, LAP_T0 - 0.5, LAP_T0 + 0.3)
        for name in ("m1", "m2", "m3"):
            s = 255.0 * u if name == "m3" else TR[name].t_end * u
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


_L4 = FL.flow_layout(4, TR)
_SITES4 = FL.chain_sites(FL.flow_crowd(3, _L4)["sites"])
_PICK = {}                      # leader key -> identity of the object the dot is on (kept while it stays valid, so the dot follows ONE bubble / molecule)


def _chain_bubbles(tt):
    """Bubbles of the chain (relay 1 + boiling) at the shot time tt of the boil shot (pure numpy, the same call as the render): (centre, radius, id)."""
    ts = tt + FL.CHAIN_T1
    v0 = FL.FlowTimeline.V0[4]
    tb, zb0 = FL.chain_boil(ts, v0)
    zc = FL.ZC0 + FL.zoff(4, ts)
    out = []
    for w, z, r, vv, i, cyc, u in FL.boil_bubbles_v4(_L4, _SITES4, tb, zb0, v0, 1.0, zc=zc, start_gate=True):
        if vv > 0.9 and i >= 0 and r > 0.0008:
            out.append((FL.lay_P(_L4, w, r * 1.02 + 0.0002, z), r, (i, cyc)))
    return out


def _boil_steam(tt):
    return dict(cands=_chain_bubbles(tt), want=(0.62, 0.36))


_LIQ_OUT4 = {}


def _boil_liquid(tt):
    """Dot of 'liquid water' (boiling): one packed liquid molecule between the tubes, at its rendered position (same function, window and agitation as
    FlowScene.frame_liquid), clear of the bubbles and of the line of sight to the hero (the render hides those)."""
    lay = _L4
    if "c" not in _LIQ_OUT4:
        q, z0 = FL.flow_crowd_liquid(lay)["outside"]
        par = FL.Particles(max(len(q), 1), 4)
        par.eps = np.zeros(len(q))
        _LIQ_OUT4["c"] = (q, z0, par, np.maximum(np.hypot(q[:, 0], q[:, 1]) - lay["r_o"], 0.0))
    q, z0, par, dwall = _LIQ_OUT4["c"]
    ts = tt + FL.CHAIN_T1
    st = flow_tl(4).at(ts)
    v0 = st["v0"]
    zc = FL.ZC0 + st["zoff"]
    cf = st["zoff"] / (v0 * ts) if ts > 1e-6 else st["cf"]
    P, dz, _a, _jg = FL.plane_crowd_world(par, q, z0, dwall, lay, ts, v0, zc, FL.ZC0, cf, FL.LIQ_W, st["out_far"][0], st["out_near"][0], st["out_far"][1], lay["R"])
    ok = np.abs(dz) < FL.LIQ_W * 0.98
    tb, zb0 = FL.chain_boil(ts, v0)
    pw = (P - lay["base"]) @ lay["w"]
    pz = (P - lay["base"]) @ lay["ax"]
    for b in FL.boil_bubbles_v4(lay, _SITES4, tb, zb0, v0, cf, zc=zc, start_gate=True):
        ok &= np.hypot(pw - b[0], pz - b[1]) > b[2] * 1.05 + lay["Rc"] * FL.H2O_EXT * 0.9
    hero = FL.hero_paths(lay, 4, ts, FL.ZC0, v0)[1]
    return dict(cands=[(P[i], lay["Rc"], ("lout", int(i))) for i in np.nonzero(ok)[0]], want=(0.64, 0.62), clear=(hero, lay["R"] * 4.6))


_MOLS = {}
_STEAM2 = None


def _outside_mols(which):
    if which not in _MOLS:
        lay = FL.flow_layout(which, TR)
        q, z0 = FL.flow_crowd(which, lay)["outside"]
        _MOLS[which] = (lay, q, z0, FL.Particles(len(q), 4))
    return _MOLS[which]


def _steam_mol(which, tt_off=0.0):
    """Steam molecules outside the central tube of relay 2 (positions of the render without the agitation jiggle: within a molecule radius)."""
    lay, q, z0, par = _outside_mols(which)

    def f(tt):
        ts = tt + tt_off
        v0, cf = FL.FlowTimeline.V0[which], FL.FlowTimeline.CFOL[which]
        zc = FL.ZC0 + FL.zoff(which, ts)
        dist = np.maximum(np.hypot(q[:, 0], q[:, 1]) - lay["r_o"], 0.0)
        P, dz, _, _ = FL.plane_crowd_world(par, q, z0, dist, lay, ts, v0, zc, FL.ZC0, cf, FL.LIQ_W, 0.0, 0.0, 0.0, lay["R"])
        ok = (np.abs(dz) < 0.04) & (np.abs(q[:, 0] * lay["side"]) > lay["r_o"] + 0.004)
        return dict(cands=[(P[i], lay["Rc"], ("mol", int(i))) for i in np.nonzero(ok)[0]], want=(0.62, 0.62))
    return f


def _hero_old2(tt):
    """Dot of 'Steam, outside' (relay 2): the steam hero m2, which is a steam molecule outside the tube. Same position as the render (hero path + hero jiggle of
    film_scenes.draw_hero), so the dot always sits on a rendered molecule (the crowd molecules depend on the render window, the hero does not)."""
    lay = FL.flow_layout(2, TR)
    st = flow_tl(2).at(tt)
    pos = FL.hero_paths(lay, 2, tt, FL.ZC0, st["v0"])[0]
    a, ph, _pt = st["m_old"]
    jph = np.random.default_rng(41).uniform(0, 2 * math.pi, (1, 3, 3))                      # film_fx: hero_jph["m2"]
    return pos + FL.jiggle(jph, ph, float(FL.agit_amp(a)) * 2.0 * lay["R"])[0]


_STEAM2 = _hero_old2


def _hero_old1(tt):
    """Dot of 'Primary water, inside the tube' (relay 1, chain scene): the old hero m1 (primary water molecule, inside the tube), position of the render."""
    lay = FL.flow_layout(4, TR)
    st = flow_tl(4).at(tt)
    pos = FL.hero_paths(lay, 4, tt, FL.ZC0, st["v0"])[0]
    a, ph, _pt = st["m_old"]
    jph = np.random.default_rng(40).uniform(0, 2 * math.pi, (1, 3, 3))                      # film_fx: hero_jph["m1"]
    return pos + FL.jiggle(jph, ph, float(FL.agit_amp(a)) * 2.0 * lay["R"])[0]


_LIQ_IN2 = {}


def _liq_in2(tt):
    """Candidates of 'Cooling water, inside the tube' (relay 2): the packed liquid molecules inside the tube, at their rendered positions (same function, same
    window and same agitation as film_scenes.FlowScene.frame with the liquid look). Molecules that the render hides (line of sight to the new hero) are
    dropped by _pick_tip (field clear)."""
    lay = FL.flow_layout(2, TR)
    if "c" not in _LIQ_IN2:
        q, z0 = FL.flow_crowd_liquid(lay)["inside"]
        par = FL.Particles(max(len(q), 1), 2)
        par.eps = np.zeros(len(q))
        _LIQ_IN2["c"] = (q, z0, par, lay["r_i"] - np.hypot(q[:, 0], q[:, 1]))
    q, z0, par, dwall = _LIQ_IN2["c"]
    st = flow_tl(2).at(tt)
    v0, cf = st["v0"], st["cf"]
    zc = FL.ZC0 + cf * v0 * tt
    P, dz, _a, _jg = FL.plane_crowd_world(par, q, z0, dwall, lay, tt, v0, zc, FL.ZC0, cf, FL.LIQ_W, st["in_far"][0], st["in_near"][0], st["in_far"][1], lay["R"])
    ok = np.abs(dz) < FL.LIQ_W * 0.98
    h_new = FL.hero_paths(lay, 2, tt, FL.ZC0, v0)[1]
    return dict(cands=[(P[i], lay["Rc"], ("lin", int(i))) for i in np.nonzero(ok)[0]], want=(0.70, 0.40), clear=(h_new, lay["R"] * 4.6), P=P)


def leaders_at(f, cam, shot):
    """Leader labels visible in this frame: text, dot position (px of the 2160 frame), text offset (px of the 1080 frame), colour name, alpha."""
    t = f / FPS
    tt = t - shot["t0"]
    pos, tgt, lens, shift, _d, _x = cam
    out = []
    for ld in LEADERS:
        if ld["shot"] != shot["name"]:
            continue
        al = min(smoothstep((tt - ld["a"]) / LEADER_FADE), 1.0 - smoothstep((tt - (ld["b"] - LEADER_FADE)) / LEADER_FADE))
        if al <= 0.004:
            continue
        tip = ld["tip"](tt)
        if isinstance(tip, dict):                       # film v4 (R10): the dot sits on one given object, chosen among candidates and followed while it is valid
            tip = _pick_tip(ld["key"], tip, pos, tgt, lens, shift)
            if tip is None:
                continue
        pr = project(pos, tgt, lens, shift, tip)
        if pr is None:
            continue
        out.append(dict(key=ld["key"], text=ld["text"], x=round((pr[0] * 0.5 + 0.5) * W, 1), y=round((0.5 - pr[1] * 0.5) * H, 1), dx=ld["dx"], dy=ld["dy"], col=ld["col"], a=round(al, 4)))
    return out


DOT_WIN = (0.10, 0.22, 0.90, 0.70)         # window of the dot (fractions of the frame): clear of the caption block, the 1D strip and the bottom HUD


def _dot_ok(pr, margin=0.0):
    x, y = pr[0] * 0.5 + 0.5, 0.5 - pr[1] * 0.5
    return DOT_WIN[0] + margin <= x <= DOT_WIN[2] - margin and DOT_WIN[1] + margin <= y <= DOT_WIN[3] - margin


def _pick_tip(key, tip, pos, tgt, lens, shift):
    cands = tip["cands"]
    if tip.get("clear") is not None:                    # the render hides the molecules that stand between the camera and the hero
        h_, r_ = tip["clear"]
        keep_ = FL.clear_line(np.array([c[0] for c in cands]), pos, h_, r_)
        cands = [c for c, k_ in zip(cands, keep_) if k_]
    ok = []
    for P, rad, ident in cands:
        pr = project(pos, tgt, lens, shift, P)
        if pr is not None and _dot_ok(pr, 0.015):
            ok.append((P, rad, ident, pr))
    if not ok:
        return None
    for P, rad, ident, pr in ok:                        # keep the object chosen before
        if _PICK.get(key) == ident:
            return P
    wx, wy = tip["want"]
    P, rad, ident, pr = min(ok, key=lambda c: (c[3][0] * 0.5 + 0.5 - wx) ** 2 + (0.5 - c[3][1] * 0.5 - wy) ** 2)
    _PICK[key] = ident
    return P


def module_gain(t, mod):
    a, b = LIGHT_UP[mod]
    return ramp(t, a, b)


# Rotation cue of the turbine shaft (spec section 6, revised): stripes on the bare shaft between the casings (x0, x1, radius of the journal, m),
# one curved arrow (x, radius, ribbon width, arc), shot-relative window (s). Turbine geometry: HP casing x 67.9 to 78.1, LP outer casings x 84.75 to 97.25,
# 102.75 to 115.25, 120.75 to 133.25, journal radius 0.38 (HP) and 0.5 (LP).
HP_SPANS = [(77.7, 80.7, 0.40)]                         # bare HP journal (radius 0.38 measured on the rotor mesh) between the casing and the coupling
LP_SPANS = [(81.6, 84.6, 0.52), (97.35, 99.6, 0.52), (100.45, 102.7, 0.52), (115.35, 117.6, 0.52), (118.3, 120.6, 0.52)]      # bare LP journals (radius 0.50 measured) + 2 cm
SHAFT_CUES = {"hp": dict(spans=HP_SPANS, arrow=dict(x=78.75, r=0.58, w=0.12, arc_deg=120.0), a=0.4, b=8.6),
              "sec_b3": dict(spans=LP_SPANS, arrow=dict(x=98.4, r=1.0, w=0.3, arc_deg=120.0), a=T_LP0 - 1.0, b=SHOT_BY_NAME["sec_b3"]["dur"] + 0.3),
              "generator": dict(spans=LP_SPANS, arrow=dict(x=98.4, r=1.0, w=0.3, arc_deg=120.0), a=-1.0, b=0.5)}
FLOW_TL = {}


def flow_tl(which):
    """Timeline of a hand-built close-up (temperatures, agitation channels, tag visibility): built once from the shot duration and the 1D outputs."""
    if which not in FLOW_TL:
        sh = next(s_ for s_ in SHOTS if s_["fx"]["kind"] == "relay" and s_["fx"]["which"] == which)
        FLOW_TL[which] = FL.FlowTimeline(which, FL.CHAIN_DUR if which == 4 else sh["dur"], NUM)
    return FLOW_TL[which]


def fx_state(t, s):
    """What animate.py draws besides the scene: kind, parameters and progress inside the shot."""
    fx = dict(s["fx"])
    fx.update(u=round((t - s["t0"]) / s["dur"], 4), tt=round(t - s["t0"], 4), shot=s["name"], scale=s["scale"])
    h = s.get("hero")
    if h and fx["kind"] in ("crowd", "sub", "cfd", "fuelctx"):
        f = min(max(int(round(t * FPS)), 0), N_FRAMES - 1)
        a_, ph_, pt_ = AG_TABLES[s["name"]]
        fx["R"] = round(float(R_SERIES[h][f]), 5)
        fx["ag"] = dict(hero=[round(float(a_[f]), 4), round(float(ph_[f]), 4), round(float(pt_[f]), 4)])
        if fx["kind"] == "crowd":
            fx["wt"] = round(SHOT_WT[s["name"]], 4)
            fx["sref"] = round(sim_of_video(h, s["t0"]), 5)
    cue = SHAFT_CUES.get(s["name"])
    if cue:
        a_, b_ = cue["a"], cue["b"]
        tt_ = t - s["t0"]
        fx["shaft"] = dict(spans=cue["spans"], arrow=cue["arrow"], a=round(min(smoothstep((tt_ - a_) / 0.5), 1.0 - smoothstep((tt_ - (b_ - 0.5)) / 0.5)), 4))
    if fx["kind"] == "sub":
        fx["sim0"] = round(sim_of_video(h, s["t0"]), 5)
    if fx["kind"] == "relay":
        fx["tt"] = round(fx["tt"] + fx.get("tt_off", 0.0), 4)               # scene time (the chain relay 1 + boiling is one scene)
        tl = flow_tl(fx["which"])
        fx["st"] = tl.at(fx["tt"])
        fx["zc0"] = FL.ZC0
    if fx["kind"] == "loops":
        if s["name"] == "reveal":
            fr = {key: round(ramp(t, t0 + 0.1, LOOP_DRAW_END.get(key, t1) - 0.4), 4) for key, _x, t0, t1, _p, _r in LABELS}
            fx["frac"] = dict(primary=fr["primary"], secondary=fr["secondary"], cooling=fr["tertiary"])
            fx["alpha"] = 1.0                                            # v4: the loops stay lit into wide1 (no fade out, no jump)
        elif s["name"] == "final":
            fx["alpha"] = round(ramp(t, s["t0"] + 0.5, s["t0"] + 1.5) * (1.0 - ramp(t, s["t1"] - 1.0, s["t1"])), 4)
        elif s["fx"].get("keep_alpha"):
            fx["alpha"] = 1.0
            fx["mix"] = round(ramp(t, s["t0"] + s["fx"]["mix_t"][0], s["t0"] + s["fx"]["mix_t"][1]), 4)          # all loops lit -> the primary alone lit
            fx["marker_a"] = round(ramp(t, s["t0"] + 0.5, s["t0"] + 1.1), 4)
        else:
            fx["alpha"] = round(min(ramp(t, s["t0"], s["t0"] + 0.5), 1.0 - ramp(t, s["t1"] - 0.5, s["t1"])), 4)
    return fx


def build_strips():
    """1D strips of the three circuits: the molecule track cut into its model segments (width ~ sqrt of the length), each split into cells
    coloured by the computed temperature; the parts simulated in 3D (vessel, tower) are marked for hatching."""
    cfd_names = {"m1": ("core", "upper_plenum", "outlet_nozzle"), "m3": ("tower_air", "plume"), "m2": ()}
    out = {}
    for name, tr in TR.items():
        segs, cells, cfd = [], [], []
        total = 0.0
        for sg in tr.segments:
            L = tr.s_at(sg["t_exit_s"]) - tr.s_at(sg["t_enter_s"])
            w = max(L, 1.2) ** 0.5
            n = max(2, int(round(w * 2.4)))
            temps = [tr.temp_at(sg["t_enter_s"] + (k + 0.5) / n * (sg["t_exit_s"] - sg["t_enter_s"])) for k in range(n)]
            segs.append(dict(name=sg["name"], w=w, t0=sg["t_enter_s"], t1=sg["t_exit_s"], s0=tr.s_at(sg["t_enter_s"]), L=L, n=n))
            cells.append(temps)
            total += w
        acc = 0.0
        flat, hatch = [], []
        for sg, temps in zip(segs, cells):
            sg["u0"], sg["u1"] = acc / total, (acc + sg["w"]) / total
            if sg["name"] in cfd_names[name]:
                if hatch and abs(hatch[-1][1] - sg["u0"]) < 1e-9:
                    hatch[-1][1] = sg["u1"]
                else:
                    hatch.append([sg["u0"], sg["u1"]])
            flat += temps
            acc += sg["w"]
        out[name] = dict(segs=segs, cells=[round(x, 1) for x in flat], cfd=hatch)
    return out


STRIPS = build_strips()


def strip_u(name, sim):
    tr = TR[name]
    st = STRIPS[name]
    i = tr.seg_at(sim)
    sg = st["segs"][i]
    f = (tr.s_at(sim) - sg["s0"]) / max(sg["L"], 1e-9)
    return sg["u0"] + min(max(f, 0.0), 1.0) * (sg["u1"] - sg["u0"])


def _vessel_u99():
    try:
        v = []
        for nm in ("vessel_slice.json", "vessel_slice_b.json"):
            v += json.load(open(os.path.join(ROOT, "out", "mesh", nm)))["fields"]["U_mag"]
        return float(np.percentile(v, 99))
    except OSError:
        return 10.0


U99 = _vessel_u99()
_ZONE_TAG = {"vessel": "3D simulation · OpenFOAM · 2.80 M cells", "tower": "3D simulation · OpenFOAM · 1.66 M cells · 55 min on 24 cores"}


def overlay_state(t, s, fx):
    """Alpha and text of the 2D overlays of a shot (tags, chart, legends): computed here, drawn by compose.py."""
    tt, dur = t - s["t0"], s["dur"]
    k = fx["kind"]
    if k == "cfd":
        t8 = tt / (dur / 8.0)
        g = 1.0 - smoothstep((t8 - 7.0) / 1.0)
        fx["tag"] = _ZONE_TAG[fx["zone"]]
        fx["tag_a"] = round(smoothstep((t8 - 1.2) / 0.6) * g, 4)
        fx["legend"] = dict(title="Velocity" if fx["zone"] == "vessel" else "Air temperature", lo="0" if fx["zone"] == "vessel" else "12 °C",
                            hi=f"{U99:.0f} m/s" if fx["zone"] == "vessel" else "34 °C", a=round(smoothstep((t8 - 3.4) / 0.8) * g, 4))
    elif k == "fuel1d":
        fx["tag"] = "1D physical model · heat conduction · 53 radial nodes"
        fx["tag_a"] = round(smoothstep((tt - 0.2) / 0.5) * (1.0 - smoothstep((tt - (dur - 0.5)) / 0.5)), 4)
    elif k == "hp1d":
        fx["tag"] = "1D physical model · 9 stages · mass and energy balance"
        fx["tag_a"] = round(smoothstep((tt - 0.2) / 0.5) * (1.0 - smoothstep((tt - (dur - 0.5)) / 0.5)), 4)


HL_SHOTS = {"sub", "cfd_vessel", "prim_b2", "sec_b1", "sec_b2", "condenser"}     # the shots of the remarks of Thomas and the shots changed by v4: every cut over HL_MIN is lifted
HL_MIN_OTHER = 0.3               # the other shots keep their v3 frames unless the ring or halo is clearly cut
HL_MIN = 0.08                    # smallest ring or halo lift (fraction of the camera distance) that is applied to a frame
OFADE_REL = (1.2, 2.9)          # seconds after the start of the containment shot (it was the absolute window 16.2 to 17.9 s of v3: the dive started at 15.0 s)

KEEP_ALT = ("cam", "tgt", "lens", "shift", "dist", "prof", "look", "rig", "cher", "rt", "reveal", "gfade", "ffade", "exposure", "samples",
            "kdist", "pos_t", "az", "el", "shadows", "mols", "fx", "hud", "shot", "scale", "drift", "rotor", "roll", "fission", "leaders", "tag", "hl")


def make_rec(f, seg, shot, clock, owners):
    t = f / FPS
    cam = camera_pose(f, seg)
    pos, tgt, lens, shift, dist, extra = cam
    prof, look = shot["prof"], shot["look"]
    rig_on = 1.0 if t >= REVEAL["nuclear"][0] + 1.0 else 0.0
    gains = {m: module_gain(t, m) for m in LIGHT_UP}
    if t >= LINK_ALL_AT:
        gains = {m: 1.0 for m in LIGHT_UP}
    c = CUR[seg]
    rig_scale = max(dist * float(c["rk"](t)), 0.008)
    gain = float(c["gain"](t))
    if shot["scale"] == "A" or prof == "ext":
        rig_scale, gain = 60.0, 1.6
    fs = SHOT_BY_NAME[FISSION_SHOT]
    fa, fb = fs["t0"], fs["t1"]
    rec = dict(
        t=round(t, 4), cam=[round(float(x), 5) for x in pos], tgt=[round(float(x), 5) for x in tgt],
        lens=round(lens, 3), shift=round(shift, 4), dist=round(float(((pos - tgt) @ (pos - tgt)) ** 0.5), 4), prof=prof, look=look,
        shot=shot["name"], scale=shot["scale"],
        az=round(extra["az"], 3), el=round(extra["el"], 3), kdist=round(extra["dist"], 4), pos_t=[round(float(x), 5) for x in extra["pos_t"]],
        rig=dict(on=rig_on, scale=round(rig_scale, 5), gain=round(gain, 3), mods=[round(gains[m], 4) for m in ("nuclear", "turbine", "site")],
                 linked_all=1 if t >= LINK_ALL_AT else 0),
        cher=round(float(c["cher"](t)), 4), rt=0 if prof in RT_OFF else 1,
        reveal={m: round(ramp(t, *REVEAL[m]), 4) for m in REVEAL},
        gfade=(1.0 if shot.get("gfade") == "full" else round(min(ramp(t, GROUND_WIN[0], GROUND_WIN[0] + 0.7), 1.0 - ramp(t, GROUND_WIN[1], GROUND_WIN[1] + 0.7)), 4)) if shot.get("gfade") else 0.0,
        roll=round(ROLL_MAX * min(ramp(t, fa - 1.0, fa - 0.1), 1.0 - ramp(t, fb - 0.5, fb + 0.4)), 3) if fa - 1.0 <= t <= fb + 0.4 else 0.0,
        exposure=round(0.7 * (1.0 - ramp(t, 4.0, 7.0)), 3) if shot["name"] in ("street", "rise") else 0.0,
        samples=40 if shot["name"] in ("fill", "fill2") else 0,
        ffade=1.0 if shot["name"] in ("fill", "fill2") else 0.0,           # the close-up draws its own flat sheet: the real insert is gone (hidden by the fade logic)
        mols=mol_states(t) if shot["scale"] != "A" or shot["name"] in ("wide1", "wide2", "wide3", "final") else [],
        rotor=round(float(ROT[f]), 5), drift=round(0.04 * t, 4), shadows=120.0 if t < 4.6 else 0.0, pulse=None,
        fission=round((t - fa) / (fb - fa), 4) if fa - 0.3 <= t <= fb + 0.3 else -1.0,
    )
    owner = owners[f]
    if owner is not None:
        tr = TR[owner]
        s = sim_of_video(owner, t)
        cf = clock[f]
        rec["hud"] = dict(circuit=HUD_NAMES[owner], place=PLACE[owner].get(tr.seg_at(s), ""), sim=round(s, 4),
                          temp=round(tr.temp_at(s), 1), p=round(tr.p_at(s) / 1e5, 4), clock=list(cf) if cf else None,
                          dec=3 if shot["name"] == "hp" else 1)
    else:
        rec["hud"] = None
    rec["anchors"] = anchors_at(f, cam)
    rec["leaders"] = leaders_at(f, cam, shot)
    rec["fx"] = fx_state(t, shot)
    rec["fx"]["dur"] = shot["dur"]
    rec["ofade"] = round(ramp(t, SHOT_BY_NAME["containment"]["t0"] + OFADE_REL[0], SHOT_BY_NAME["containment"]["t0"] + OFADE_REL[1]), 4)       # loops 2 to 4 dissolve while the dive enters the containment
    overlay_state(t, shot, rec["fx"])
    if rec["fx"]["kind"] == "relay":
        fxr = rec["fx"]
        w_, st_ = fxr["which"], fxr["st"]
        if rec["hud"] is not None and w_ != 2:                 # relay 2: the HUD keeps the 1D value of m2 until the switch to m3 (below)
            new_ = w_ == 3 or (w_ == 4 and fxr["tt"] > FL.CHAIN_T1)
            rec["hud"]["temp"] = round(st_["T_new"] if new_ else st_["T_old"], 1)          # the HUD follows the molecule of the scene, not the 1D track at the hand-off
        if w_ == 2 and rec["hud"] is not None and (st_["tag_a"] > 0.004 or st_["born"] >= 0.35):
            # fix round 2: once the third molecule (cooling water) is tagged, the HUD follows it: its own circuit, place, time and pressure, and the SAME
            # temperature as the tag on the molecule (the steam hero left behind keeps the secondary circuit until then)
            tr3 = TR["m3"]
            s3 = sim_of_video("m3", t)
            r3 = rate_of_video("m3", t)
            ck = ("slow motion", nice(r3)) if r3 >= 1.8 else (("sped up", nice(1.0 / r3)) if r3 <= 0.55 else None)
            rec["hud"] = dict(circuit=HUD_NAMES["m3"], place=PLACE["m3"].get(tr3.seg_at(s3), ""), sim=round(s3, 4), temp=round(float(tr3.temp_at(s3)), 2),
                              p=round(tr3.p_at(s3) / 1e5, 4), clock=list(ck) if ck else None, dec=1)
        if w_ in (1, 2, 4) and st_["tag_a"] > 0.004:
            lay_ = FL.flow_layout(w_, TR)
            newp = FL.hero_paths(lay_, w_, fxr["tt"], FL.ZC0, st_["v0"])[1]
            pr_ = project(pos, tgt, lens, shift, newp)
            if pr_ is not None:
                T_tag = round(float(TR["m3"].temp_at(sim_of_video("m3", t))), 2) if w_ == 2 else st_["T_new"]      # relay 2: the 1D value of m3, as in the HUD (fix round 3)
                rec["tag"] = dict(x=round((pr_[0] * 0.5 + 0.5) * W, 1), y=round((0.5 - pr_[1] * 0.5) * H, 1), T=T_tag, a=round(st_["tag_a"], 4),
                                  dx=130, dy=-150)
    if shot["name"] in ("fill", "fill2"):
        # temperature tag of the hero on the film (then in the gap): the value follows the 1D track of m3
        sim_h = sim_of_video("m3", t)
        p_h = np.asarray(TR["m3"].pos(sim_h), float).copy()
        tt_h = t - shot["t0"]
        p_h[0] = FILL_LAY["x_front"] + FL.fill_detach(shot["name"], tt_h)
        pr_h = project(pos, tgt, lens, shift, p_h)
        a_h = smoothstep((tt_h - 0.25) / 0.5) if shot["name"] == "fill" else 1.0 - smoothstep((tt_h - (shot["dur"] - 0.3)) / 0.3)
        if pr_h is not None and a_h > 0.004:
            rec["tag"] = dict(x=round((pr_h[0] * 0.5 + 0.5) * W, 1), y=round((0.5 - pr_h[1] * 0.5) * H, 1), T=round(float(TR["m3"].temp_at(sim_h)), 1), a=round(a_h, 4),
                              dx=130, dy=-110)
    h = shot.get("hero")
    if h and rec["fx"]["kind"] in ("crowd", "sub", "cfd"):
        dt = 1.0 / 30.0
        p1 = TR[h].pos(sim_of_video(h, min(t + dt, T_TOTAL)))
        p0 = TR[h].pos(sim_of_video(h, max(t - dt, 0.0)))
        rec["fx"]["vh"] = round(float(np.linalg.norm(p1 - p0)) / (2 * dt), 4)
    if h and rec["fx"]["kind"] == "loops":
        pr = project(pos, tgt, lens, shift, TR[h].pos(sim_of_video(h, t)))
        if pr is not None:
            rec["marker"] = [round((pr[0] * 0.5 + 0.5) * W, 1), round((0.5 - pr[1] * 0.5) * H, 1)]
    if h and shot.get("hud") and rec["fx"]["kind"] != "cfd" and shot["scale"] != "A":
        rec["strip"] = dict(hero=h, u=round(strip_u(h, sim_of_video(h, t)), 4))
    return rec


def plan():
    frames = []
    owners = [hud_owner(f) for f in range(N_FRAMES)]
    clock = hud_frames(owners)
    for f in range(N_FRAMES):
        t = f / FPS
        shot = shot_at(t)
        seg = shot["seg"]
        rec = make_rec(f, seg, shot, clock, owners)
        sg = SEGMENTS[seg]
        if seg > 0 and t - sg["t0"] < sg["xf"]:
            pshot = SEGMENTS[seg - 1]["shots"][-1]
            alt = make_rec(f, seg - 1, pshot, clock, owners)
            rec["alt"] = {k: alt.get(k) for k in KEEP_ALT}
            rec["xfade"] = round(1.0 - smoothstep((t - sg["t0"]) / sg["xf"]), 4)       # weight of the previous segment
            rec["dip"] = bool(shot.get("handbuilt"))                               # hand-built scenes: dip through black instead of a double exposure
            if shot.get("hud_fade"):
                rec["hud_a"] = round(1.0 - rec["xfade"], 4)                         # the HUD and the 1D strip come in with the new shot, not at the first frame of the dissolve
        frames.append(rec)
    lift_p = os.path.join(ROOT, "out", "video", "hero_lift_v4.json")          # clearance of the hero ring and halo (animate.py --hero-clear, then copied to this name)
    if os.path.exists(lift_p):
        for key, tbl in json.load(open(lift_p))["table"].items():
            shot_hl = frames[int(key.rstrip("a"))]["shot"]
            if max(max(a) for v in tbl.values() for a in v.values()) < (HL_MIN if shot_hl in HL_SHOTS else HL_MIN_OTHER):      # a small cut is not visible: keep the v3 frame (rule 0)
                continue
            if key.endswith("a"):
                if frames[int(key[:-1])].get("alt"):
                    frames[int(key[:-1])]["alt"]["hl"] = tbl
            else:
                frames[int(key)]["hl"] = tbl
    for s in SHOTS:                      # crowd window of every follow: one constant half width in arclength per shot (no breathing of the crowd, R1)
        if not (s.get("hero") and s["fx"]["kind"] == "crowd" and not s["fx"].get("fillfilm") and not s["fx"].get("cond")):
            continue
        a, b = int(round(s["t0"] * FPS)), min(int(round(s["t1"] * FPS)), N_FRAMES)
        tr = TR[s["hero"]]
        win = 1e-3
        for f in range(a, b):
            m = next((m for m in frames[f]["mols"] if m["id"] == s["hero"]), None)
            if m is None:
                continue
            win = max(win, 0.6 * float(np.linalg.norm(np.asarray(tr.pos(m["sim"])) - np.asarray(frames[f]["cam"]))))      # covers the screen
        for f in range(a, b):
            frames[f]["fx"]["win"] = round(win, 4)
    meta = dict(fps=FPS, n=N_FRAMES, width=W, height=H, t_total=T_TOTAL, captions=CAPTIONS,
                labels=[dict(key=k, text=x, t0=a, t1=b) for k, x, a, b, _p, _r in LABELS],
                end_t0=END_T0, end=END, honesty=HONESTY, simulated=SIMULATED, fission=[fs_["t0"] for fs_ in [SHOT_BY_NAME[FISSION_SHOT]]] + [SHOT_BY_NAME[FISSION_SHOT]["t1"]],
                numbers=NUM, clock_pts=CLOCK_PTS, follow=FOLLOW_RANGES, mol_windows=MOL_WINDOWS, key_stills=KEY_STILLS,
                shots=[dict(name=s["name"], t0=s["t0"], t1=s["t1"], dur=s["dur"], scale=s["scale"], hero=s.get("hero"), cut=bool(s.get("cut", True)),
                            sim=s.get("sim"), seg=s["seg"], fx=s["fx"]["kind"]) for s in SHOTS],
                xfade=XFADE, xfades={s_["name"]: SEGMENTS[s_["seg"]]["xf"] for s_ in SHOTS if SEGMENTS[s_["seg"]]["shots"][0] is s_}, strips=STRIPS)
    return dict(meta=meta, frames=frames)


# ---------------------------------------------------------------------------
# Camera report
# ---------------------------------------------------------------------------
def shot_metrics(pl):
    fr = pl["frames"]
    cam = np.array([x["cam"] for x in fr])
    tgt = np.array([x["tgt"] for x in fr])
    out = {}
    for s in SHOTS:
        a, b = int(round(s["t0"] * FPS)), min(int(round(s["t1"] * FPS)), len(fr) - 1)
        m = dict(pos_ratio=0.0, rot=0.0, lens=0.0, hero_fh=0.0, vis=None, out=0, central=0, n=0)
        for f in range(a + 1, b):
            d = float(np.linalg.norm(cam[f] - tgt[f]))
            sp = float(np.linalg.norm(cam[f] - cam[f - 1])) * FPS
            m["pos_ratio"] = max(m["pos_ratio"], sp / max(d, 1e-9))
            v0, v1 = tgt[f - 1] - cam[f - 1], tgt[f] - cam[f]
            ang = math.degrees(math.acos(float(np.clip(v0 @ v1 / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12), -1, 1))))
            m["rot"] = max(m["rot"], ang * FPS)
            m["lens"] = max(m["lens"], abs(fr[f]["lens"] / fr[f - 1]["lens"] - 1.0) * FPS * 100.0)
        h = s.get("hero")
        if h and s["scale"] != "A" and not s.get("handbuilt"):
            n = out_ = cen = 0
            sp_max = 0.0
            for f in range(a + 1, b):
                ms = [x for x in fr[f]["mols"] if x["id"] == h and not x.get("lap")]
                ms0 = [x for x in fr[f - 1]["mols"] if x["id"] == h and not x.get("lap")]
                if not ms or not ms0:
                    continue
                p, p0 = TR[h].pos(ms[0]["sim"]), TR[h].pos(ms0[0]["sim"])
                dd = float(np.linalg.norm(np.asarray(fr[f]["cam"]) - p))
                sp_max = max(sp_max, float(np.linalg.norm(p - p0)) * FPS / (dd * SENSOR_H / fr[f]["lens"]))
                pr = project(fr[f]["cam"], fr[f]["tgt"], fr[f]["lens"], fr[f]["shift"], p)
                n += 1
                if pr is None or abs(pr[0]) > 0.92 or abs(pr[1]) > 0.94:
                    out_ += 1
                elif abs(pr[0]) > 1 / 3 or abs(pr[1]) > 1 / 3 + 0.17:
                    cen += 1
            m.update(hero_fh=sp_max, n=n, out=out_, central=cen, vis=100.0 * (n - out_) / max(n, 1))
        out[s["name"]] = m
    return out


def check(pl):
    print(f"duration {T_TOTAL:.1f} s, {N_FRAMES} frames, {len(SHOTS)} shots, {len(SEGMENTS)} camera segments")
    print("numbers:", {k: round(v, 3) if isinstance(v, float) else v for k, v in NUM.items()})
    met = shot_metrics(pl)
    for s in SHOTS:
        m = met[s["name"]]
        lim = {"C": 0.15, "B": 0.30}.get(s["scale"])
        flag = "" if lim is None or m["hero_fh"] <= lim + 1e-6 else "  <-- hero speed over the limit"
        vis = "" if m["vis"] is None else f"  vis {m['vis']:.0f} %"
        print(f"{s['name']:14s} {s['scale']} {s['t0']:6.1f}-{s['t1']:6.1f}  pos {m['pos_ratio']:.2f}/s  rot {m['rot']:5.1f} deg/s  lens {m['lens']:5.1f} %/s  "
              f"hero {m['hero_fh']:.3f} fh/s{vis}{flag}")
    return met


def write_report(pl, met):
    walls = {}
    p = os.path.join(ROOT, "out", "video", "cam_walls.json")
    if os.path.exists(p):
        walls = json.load(open(p))
    lines = ["# Film v2: camera report", "",
             f"Plan: {T_TOTAL:.1f} s, {N_FRAMES} frames at {FPS} fps, {len(SHOTS)} shots, {len(SEGMENTS)} camera segments "
             f"(crossfade of {XFADE} s between segments, outside the move limits).", "",
             "Limits (spec): position speed <= 0.35 x camera-target distance per second, view rotation <= 20 deg/s, lens change <= 15 %/s,",
             "hero on-screen speed <= 0.15 frame heights/s in C and <= 0.30 in B (A: the hero holds), at most one wall crossed per move,",
             "hero visible in >= 90 % of the frames of a follow. The hero clock inside a shot gives a constant screen speed by construction.", "",
             "| shot | scale | t (s) | pos ratio max (/s) | rot max (deg/s) | lens max (%/s) | hero max (fh/s) | limit | walls crossed (max per move / total) | hero visible (%) | blockers |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    worst = dict(pos=0, rot=0, lens=0, B=0, C=0)
    for s in SHOTS:
        m = met[s["name"]]
        w = walls.get("shots", {}).get(s["name"], {})
        lim = {"C": "0.15", "B": "0.30"}.get(s["scale"], "-")
        wc = f"{w.get('max_cross', 'n/a')} / {w.get('total_cross', 'n/a')}"
        vis = w.get("visible_pct", m["vis"])
        vis_s = "-" if vis is None else f"{vis:.0f}"
        bl = ", ".join(f"{k} {v}" for k, v in list(w.get("who", {}).items())[:3]) or "-"
        lines.append(f"| {s['name']} | {s['scale']} | {s['t0']:.1f} to {s['t1']:.1f} | {m['pos_ratio']:.2f} | {m['rot']:.1f} | {m['lens']:.1f} | "
                     f"{m['hero_fh']:.3f} | {lim} | {wc} | {vis_s} | {bl} |")
        worst["pos"] = max(worst["pos"], m["pos_ratio"])
        worst["rot"] = max(worst["rot"], m["rot"])
        worst["lens"] = max(worst["lens"], m["lens"])
        if s["scale"] in ("B", "C"):
            worst[s["scale"]] = max(worst[s["scale"]], m["hero_fh"])
    lines += ["", f"Maxima over the film: position ratio {worst['pos']:.2f}/s, rotation {worst['rot']:.1f} deg/s, lens {worst['lens']:.1f} %/s, "
              f"hero speed B {worst['B']:.3f} fh/s, C {worst['C']:.3f} fh/s.", "",
              "Walls: ray casts between the camera positions of consecutive frames inside a camera segment (animate.py --walls). Visibility: the hero "
              "projected inside the frame and not hidden by a wall (ray test). Hand-built scenes (relay, fuel 1D, CFD) show a ghosted or black "
              "context: no wall test there.", ""]
    clk = [f"- {s['name']}: {s['hero']} sim {s['sim'][0]:.4f} to {s['sim'][1]:.4f} s in {s['dur']:.1f} s of video (screen speed "
           f"{SHOT_SCREEN_SPEED.get(s['name'], 0):.3f} fh/s)" for s in SHOTS if s.get("hero")]
    lines += ["## Clock per shot", ""] + clk + [""]
    cc = os.path.join(ROOT, "out", "video", "crowd_check.json")
    if os.path.exists(cc):
        cd = json.load(open(cc))
        tot = cd["total"]
        lines += ["## Crowd and container checks (key stills, animate.py --crowd-check)", "",
                  "Rule: the crowd stays inside the fluid volume of its segment (distance to the axis <= 0.8 x inner radius, molecule radius included) and the "
                  "hero is never shown without the pipe or equipment that holds it in the frame.", "",
                  f"- Crowd molecules checked: {tot['crowd']}. Outside the fluid volume by the radius table: **{tot['out_table']}**. "
                  f"Outside by a ray cast from the axis (pipes): **{tot['out_ray']}**.",
                  f"- Key stills with a visible hero: {tot['hero_frames']}. Hero container out of frame or hero hidden by a wall: **{len(tot['hero_fail'])}** "
                  f"{tot['hero_fail']}.", "",
                  "| still | shot | crowd | outside (table) | outside (ray) | container in frame | hero hidden by |", "|---|---|---|---|---|---|---|"]
        for r in cd["rows"]:
            if r["crowd"] or r["hero_checked"]:
                lines.append(f"| {r['still']} | {r['shot']} | {r['crowd']} | {r['out_table']} | {r['out_ray']} | "
                             f"{', '.join(r.get('container', [])) or '-'} | {r.get('hero_blocked') or '-'} |")
        lines.append("")
    open(os.path.join(ROOT, "out", "video", "v2_camera_report.md"), "w").write("\n".join(lines))
    print("wrote out/video/v2_camera_report.md")


def main():
    load_adjust()
    pl = plan()
    out = os.path.join(ROOT, "out", "video")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "plan.json"), "w") as fh:
        json.dump(pl, fh, separators=(",", ":"), ensure_ascii=False)
    met = None
    if "--quiet" not in sys.argv:
        met = check(pl)
    if "--report" in sys.argv:
        write_report(pl, met or shot_metrics(pl))
    print("wrote", os.path.join(out, "plan.json"))


if __name__ == "__main__":
    main()
