"""Film v2 test images (phase 1): raw 2160x2700 renders in out/video/v2_tests/raw/NAME.png and a NAME.json sidecar with what compose.py
must draw on top (captions, projected anchors, 1D strip, profile curve). Run through animate.py:

  blender -b --factory-startup -P blender/plant/animate.py -- --v2 subchannel,relay1 [--samples 64]
"""
import json
import math
import os
import time

import numpy as np
from mathutils import Matrix, Vector

import fx as FX

OUT = None
A = None            # animate module namespace
PLAN = None


def log(*a):
    print("[v2]", *a, flush=True)


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------
def orbit(tgt, az, el, dist):
    a, e = math.radians(az), math.radians(el)
    return np.asarray(tgt, float) + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def base_rec(t_plan, **kw):
    rec = json.loads(json.dumps(PLAN["frames"][int(t_plan * 30)]))
    rec.update(mols=[], pulse=None, roll=0.0, hud=None, anchors={}, fission=-1.0, exposure=0.0, samples=0, shadows=0.0)
    rec.update(kw)
    return rec


def place_camera(rec, cam, tgt, lens, shift=0.0, rig_scale=None, gain=1.0):
    cam, tgt = np.asarray(cam, float), np.asarray(tgt, float)
    rec.update(cam=list(cam), tgt=list(tgt), lens=lens, shift=shift, dist=float(np.linalg.norm(cam - tgt)))
    rec["rig"].update(scale=rig_scale if rig_scale else rec["dist"] * 0.07, gain=gain, mods=[1, 1, 1], linked_all=1, on=1.0)
    return rec


def project(cam, tgt, lens, shift, p):
    """Frame pixel (2160x2700) of a world point, same camera model as video_plan.project."""
    pos, tg = np.asarray(cam, float), np.asarray(tgt, float)
    f = tg - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= max(np.linalg.norm(r), 1e-12)
    u = np.cross(r, f)
    d = np.asarray(p, float) - pos
    dep = float(d @ f)
    tv = (36.0 / 2.0) / lens
    x = float(d @ r) / dep / (tv * 0.8)
    y = float(d @ u) / dep / tv - 2 * shift
    return [round((x * 0.5 + 0.5) * 2160, 1), round((0.5 - y * 0.5) * 2700, 1), dep]


def finish(name, rec, side=None):
    """Apply the frame, call the per-test fx (already done by the caller), render and write the sidecar."""
    sc = A.ST["sc"]
    link_receivers(list(FX.fx_collection().objects))
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    path = os.path.join(OUT, "raw", f"{name}.png")
    sc.render.filepath = path
    t0 = time.time()
    A.bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    json.dump(dict(side or {}, render_s=round(dt, 2)), open(os.path.join(OUT, "raw", f"{name}.json"), "w"))
    log(f"{name} rendered in {dt:.1f}s")


def link_receivers(obs):
    """Props made here must receive the studio rig (light linking)."""
    for ob in obs:
        for col in (A.ST["recv_all"], A.ST["recv"]["nuclear"]):
            if ob.name not in col.objects:
                col.objects.link(ob)


VESSEL_PARTS = ("barrel", "cherenkov", "fuel", "fuel_nozzles", "guide_tubes", "head", "lower_core_plate", "lower_support",
                "outlet_insert", "upper_core_plate", "upper_support", "vessel")


def reset_fx():
    FX.clear_collection(FX.fx_collection())
    for nm in VESSEL_PARTS:                 # the vessel moment hides them: always start from the visible state
        ob = A.bpy.data.objects.get(nm)
        if ob is not None:
            ob.hide_render = False
    A.ST["cur_prof"] = None
    A.ST["cur_prof"] = None             # force the shot profile (visibility) to be applied again


# ---------------------------------------------------------------------------
# (a) subchannel: crowd, heat waves, hero
# ---------------------------------------------------------------------------
def fuel_frame():
    ob = A.bpy.data.objects["fuel_insert_frame"]
    M = ob.matrix_world.copy()
    return M


def t_subchannel(t_anim=0.0):
    import common as C
    reset_fx()
    rec = base_rec(29.0)
    fm = fuel_frame()
    O = np.array(fm.translation)
    P_ = 0.0125984
    r_o, r_g = 0.004572, 0.00612

    def W(local):                                  # rod-local (x, y, z offset from O) to world
        v = fm @ Vector(local)
        return np.array(v)

    def Wdir(local):
        v = fm.to_3x3() @ Vector(local)
        return np.array(v)

    az, el, dist, lens = -80.0 + 60.0, 6.0, 0.22, 100.0
    sim = 0.4103
    hero_pos = O + np.array([0.0, 0.0, -0.03])
    fdir = np.array(tgt_pre := (O + np.array([0, 0, -0.018]))) - orbit(tgt_pre, az, el, dist)
    sc_right = np.cross(fdir / np.linalg.norm(fdir), [0, 0, 1.0])
    tw = Wdir((-1.0, 1.0, 0.0))
    tw = tw / np.linalg.norm(tw) * (1 if tw @ sc_right > 0 else -1)
    hero_pos = hero_pos + tw * 0.0024
    tgt = hero_pos + np.array([0.0, 0.0, 0.012])
    cam = orbit(tgt, az, el, dist)
    place_camera(rec, cam, tgt, lens, rig_scale=0.016, gain=1.0)
    rec["prof"], rec["rt"], rec["cher"] = "nuc", 0, 0.02
    A.set_frame(rec)

    hero_z_local = hero_pos[2] - O[2]
    hero_local_xy = np.array(fm.inverted() @ Vector(hero_pos))[:2]
    R_o = 0.0013
    R_o_hero = 0.0017
                                     # oxygen radius of the hero (molecule width 4.2 R about 4 % of the frame)
    cut_c = np.array([-0.5 * P_, -0.5 * P_])
    gts = {(1.5, 1.5), (0.5, 3.5), (3.5, 0.5), (3.5, 3.5)}
    rods = []
    for ia in range(-3, 8):
        for ib in range(-3, 8):
            a, b = ia - 0.5, ib - 0.5
            if a < -1.5 or b < -1.5 or a > 3.5 or b > 3.5 or a + b < -0.5:
                continue
            rods.append((a * P_, b * P_, r_g if (a, b) in gts else r_o))
    rods = np.array(rods + [(cut_c[0], cut_c[1], r_o)])

    def accept(q):                                 # q in rod-local coordinates
        ok = (q[:, 0] + q[:, 1]) / math.sqrt(2) >= -P_ / math.sqrt(2) + 0.0011
        ok &= (q[:, 0] + q[:, 1]) / math.sqrt(2) <= -P_ / math.sqrt(2) + 0.030
        for rx, ry, rr in rods:
            ok &= np.hypot(q[:, 0] - rx, q[:, 1] - ry) > rr + 0.0007
        # keep the hero's own neighbourhood clear
        ok &= np.linalg.norm(q - np.array([hero_local_xy[0], hero_local_xy[1], hero_z_local]), axis=1) > R_o_hero * 8.0
        return ok

    # rebuild the kept rods ourselves so that the rods standing between the camera and the hero can be left out (cut-away)
    src = A.bpy.data.objects["fuel_rods"]
    mats = [m for m in src.data.materials]
    cam2, hero2 = cam[:2], hero_pos[:2]
    seg = hero2 - cam2
    segl = np.linalg.norm(seg)
    keep_n, keep_g = [], []
    for rx, ry, rr in rods[:-1]:
        c = W((rx, ry, 0.0))[:2]
        tpar = float((c - cam2) @ seg) / segl ** 2
        perp = np.linalg.norm(c - (cam2 + seg * min(max(tpar, 0), 1)))
        if tpar < 1.0 and perp < rr + 0.0016:
            continue
        (keep_g if rr > r_o + 1e-6 else keep_n).append((rx, ry, rr))
    A.bpy.data.objects["fuel_rods"].hide_render = True
    cv, cf = FX.unit_cylinder(40)
    new_obs = []
    for lst, mt in ((keep_n, mats[0]), (keep_g, mats[1] if len(mats) > 1 else mats[0])):
        if not lst:
            continue
        V, F = [], []
        for i, (rx, ry, rr) in enumerate(lst):
            loc = cv * np.array([rr, rr, 1.2]) + np.array([rx, ry, -0.6])
            V.append(np.array([W(p) for p in loc]))
            F.append(cf + i * len(cv))
        ob = FX.new_object("rods_v2", FX.fx_collection(), mt, shadow=True)
        FX.set_mesh(ob, np.concatenate(V), np.concatenate(F))
        new_obs.append(ob)
    crowd = FX.Crowd("sub", (-0.026, -0.026, -0.090), (0.036, 0.036, 0.006), 520, accept, flow=(0, 0, 1), seed=3, min_dist=R_o * 3.6)
    # crowd positions are rod-local: transform to world once
    crowd.P0 = np.array([W(p) for p in crowd.P0])
    crowd.lo, crowd.hi = np.array([0, 0, O[2] - 0.090]), np.array([0, 0, O[2] + 0.006])
    crowd.update(t_anim, 0.0, R_o, lum=0.11, visible=FX.clear_line_of_sight(crowd.positions(t_anim, 0.0), cam, hero_pos, R_o_hero * 4.6))

    hero = FX.Hero("m1")
    hero.update(hero_pos, R_o_hero, 310.0, cam, t=t_anim, ring=0.9, halo=1.0, lift=0.0)

    # heat waves on the cut plane: rows of arcs moving outward from the rod axis, through the cladding, into the water
    wv = FX.Layer("heat_waves", strength=7.0, col=FX.fx_collection())
    heat = FX.lin(FX.HEAT)
    tvec = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2)
    nvec = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)
    axis_pt = np.array([cut_c[0], cut_c[1], 0.0])
    lam = 0.0036
    pls, wds, als = [], [], []
    wpx = FX.wpp(tgt, cam, lens)
    rows = np.arange(-0.092, 0.012, 0.0084)
    for ri, zk in enumerate(rows):
        for side in (1, -1):
            for j in range(6):
                s = ((t_anim * 0.004 + ri * 0.37 * lam + side * 0.5 * lam * 0.3) % lam) + j * lam
                env = FX.smoothstep(s / 0.0035) * (1.0 - FX.smoothstep((s - 0.010) / 0.007))
                if env < 0.02:
                    continue
                u = np.linspace(-1, 1, 14)
                half = 0.0030
                pts_local = []
                for uu in u:
                    x = side * (s + 0.0010 * (1 - uu * uu))
                    pts_local.append(axis_pt + tvec * x + np.array([0, 0, zk + uu * half]))
                pts = np.array([W(p) for p in pts_local])
                pls.append(pts)
                wds.append(5.4 * wpx)
                als.append(env * (1 - 0.35 * np.abs(u)))
    wv.fill(*FX.ribbons(pls, wds, als, heat, cam, lift=0.0004))

    # trail of the hero (comet) from the track
    tr = FX.Trail("m1")
    L = 170 * wpx
    zs = np.linspace(0, L * 1.8, 26)
    tr.update(hero_pos[None, :] + np.c_[np.zeros(26), np.zeros(26), -zs] + np.array([0, 0, -R_o * 0.5]),
              [A.TRACKS["m1"].temp_at(sim - 0.012 * z / L) for z in zs], R_o_hero, cam, 1.0)

    finish("a_subchannel", rec, dict(
        caption="Follow this water molecule", hero_px=project(cam, tgt, lens, 0.0, hero_pos)[:2],
        hud=dict(circuit="Primary circuit", place="Core", sim=0.41, temp=310.0, p=155.0, dec=1, clock=["slow motion", 10])))


# ---------------------------------------------------------------------------
# (c) wide transition shot: the plant in cut-away, the three circuits as loops, the active one lit, "you are here"
# ---------------------------------------------------------------------------
def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def t_wide(active="secondary", name="c_wide2"):
    reset_fx()
    rec = base_rec(15.0)
    G0 = -4.0
    tgt = np.array([176.0, 74.0, G0 + 42.0])
    az, el, dist, lens = -80.0, 29.0, 520.0, 30.0
    cam = orbit(tgt, az, el, dist)
    place_camera(rec, cam, tgt, lens, rig_scale=60.0, gain=1.6)
    rec["prof"], rec["look"], rec["rt"], rec["cher"] = "all", 1.0, 1, 0.32
    A.set_frame(rec)
    paths = FX.circuit_paths(A.ROOT, A.TRACKS)
    loops = FX.Loops(paths)
    loops.update(cam, lens, active, px=14.0, dim=0.4)
    hero_name = {"primary": "m1", "secondary": "m2", "cooling": "m3"}[active]
    hero_pos = {"primary": A.TRACKS["m1"].pos(0.45), "secondary": A.TRACKS["m2"].pos(0.0), "cooling": A.TRACKS["m3"].pos(0.0)}[active]
    px = project(cam, tgt, lens, 0.0, hero_pos)
    items = [(k, FX.CIRCUIT_NAMES[k], hexrgb(FX.CIRCUIT_COLORS[k])) for k in ("primary", "secondary", "cooling")]
    finish(name, rec, dict(
        caption=FX.CIRCUIT_NAMES[active], caption_size=44, hero_px=px[:2],
        draw=[dict(kind="marker", x=px[0], y=px[1], r=30, phase=0.35, text="you are here"),
              dict(kind="legend", active=active, items=items, x=75, y=1130)]))


# ---------------------------------------------------------------------------
# (d) 1D moment of the fuel rod
# ---------------------------------------------------------------------------
def t_fuel1d(n_frac=1.0, name="d_fuel1d"):
    reset_fx()
    f1 = json.load(open(os.path.join(A.ROOT, "out", "fuel1d.json")))
    g = f1["geometry_m"]
    prof = f1["profile_avg"]
    cells = FX.fuel_cells(prof, g["pellet_radius"], g["clad_inner_radius"], g["clad_outer_radius"])
    rec = base_rec(29.0)
    center = np.array(A.bpy.data.objects["fuel_insert_frame"].matrix_world.translation) + np.array([0.0, 0.0, -0.03])
    tgt = center + np.array([0.0, 0.0, -0.0015])
    az, el, dist, lens = -62.0, 58.0, 0.056, 100.0
    cam = orbit(tgt, az, el, dist)
    place_camera(rec, cam, tgt, lens, shift=-0.15, rig_scale=0.01, gain=1.0)
    rec["prof"], rec["rt"], rec["cher"], rec["look"] = "nuc", 0, 0.0, 0.0
    A.set_frame(rec)
    A.BP.set_visibility(("zzz",), ())            # nothing but the section on the black studio background
    wpx = FX.wpp(tgt, cam, lens)
    rs = FX.RodSection()
    rs.update(cells, center, len(cells) * n_frac, gap=3.4 * wpx, height=0.0016, flash=0.8)
    nodes = [(round(a, 7), round(b, 7), round(T, 1), k) for a, b, T, k in cells]
    finish(name, rec, dict(
        tag="1D physical model · heat conduction · %d radial nodes" % len(cells), tag_y=842,
        draw=[dict(kind="profile", r=[p[0] * 1000 for p in prof], T=[p[1] for p in prof], n_shown=len(cells) * n_frac,
                   r_pel=g["pellet_radius"] * 1000, r_clad_i=g["clad_inner_radius"] * 1000, r_clad_o=g["clad_outer_radius"] * 1000,
                   box=[75, 892, 1005, 1290])]))


# ---------------------------------------------------------------------------
# (e) 1D moment of the HP turbine
# ---------------------------------------------------------------------------
def t_hp1d(n_lit=9, name="e_hp1d"):
    reset_fx()
    sec = json.load(open(os.path.join(A.ROOT, "out", "secondary1d.json")))
    stages = [s for s in sec["stages"] if s["turbine"] == "hp"]
    geom = A.BP.TUR.stage_geometry("hp")
    boxes = FX.StageBoxes.layout(geom, 73.0)
    x0 = boxes[0][0]
    rec = base_rec(61.0)
    ctr = np.array([0.5 * (x0 + boxes[-1][0] + boxes[-1][1]), 0.0, 12.5])
    az, el, dist, lens = -90.0, 22.0, 6.9, 40.0
    tgt = ctr + np.array([0.0, 0.0, 0.1])
    cam = orbit(tgt, az, el, dist)
    place_camera(rec, cam, tgt, lens, shift=0.05, rig_scale=dist * 0.2, gain=1.1)
    rec['exposure'] = -0.55
    rec["prof"], rec["rt"], rec["cher"], rec["look"] = "turb", 0, 0.0, 0.0
    A.set_frame(rec)
    wpx = FX.wpp(tgt, cam, lens)
    sb = FX.StageBoxes()
    show = [1.0 if i < n_lit else 0.0 for i in range(9)]
    sb.update(stages, boxes, (0.0, 12.5), cam, show, 4.6 * wpx)
    labels = []
    for i, (s, (xs, ln, r_o)) in enumerate(zip(stages, boxes)):
        top = project(cam, tgt, lens, 0.05, (xs + ln / 2, 0.0, 12.5 + r_o + 0.08))
        labels.append(dict(i=i + 1, x=top[0], y=top[1], p=s["p_in_pa"] / 1e5, t=s["t_in_c"], on=show[i]))
    finish(name, rec, dict(tag="1D physical model · 9 stages · mass and energy balance", tag_y=170,
                           draw=[dict(kind="stages", labels=labels)]))


# ---------------------------------------------------------------------------
# (h) follow with the 1D strip: m1 in the hot leg, crowd inside the pipe
# ---------------------------------------------------------------------------
def primary_strip(sim, cells_per_s=3.0):
    """Cells and hero position of the 1D strip of the primary circuit (data/primary/loop1d.json), from the molecule's own time."""
    d = json.load(open(os.path.join(A.ROOT, "data", "primary", "loop1d.json")))
    segs = d["segments"]
    T = d["loop_time_s"]
    cells = []
    for s_ in segs:
        n = max(1, int(round((s_["t_exit_s"] - s_["t_enter_s"]) * cells_per_s)))
        for k in range(n):
            w = (k + 0.5) / n
            cells.append((s_["t_enter_s"] + (k + 0.5) / n * (s_["t_exit_s"] - s_["t_enter_s"]), s_["t_in_c"] + w * (s_["t_out_c"] - s_["t_in_c"])))
    tr = A.TRACKS["m1"]
    seg = tr.segments[tr.seg_at(sim)]
    ls = next(x for x in segs if x["name"] == seg["name"])
    f = (sim - seg["t_enter_s"]) / (seg["t_exit_s"] - seg["t_enter_s"])
    hero_t = ls["t_enter_s"] + f * (ls["t_exit_s"] - ls["t_enter_s"])
    cfd = [[next(x for x in segs if x["name"] == "inlet_nozzle")["t_enter_s"] / T, next(x for x in segs if x["name"] == "outlet_nozzle")["t_exit_s"] / T]]
    # the model's cells are drawn with a width proportional to their transit time
    return dict(cells=[c[1] for c in cells], hero=hero_t / T, cfd=cfd, name="1D model", n_cells=len(cells))


def t_follow_strip(name="h_follow_strip"):
    reset_fx()
    rec0 = PLAN["frames"][int(36.1 * 30)]
    sim = [m for m in rec0["mols"] if m["id"] == "m1"][0]["sim"]
    rec = base_rec(36.1)
    rec["rig"]["mods"], rec["rig"]["linked_all"] = [1, 1, 1], 1
    A.set_frame(rec)
    cam, tgt, lens = np.array(rec["cam"]), np.array(rec["tgt"]), rec["lens"]
    tr = A.TRACKS["m1"]
    hero_pos = np.array(tr.pos(sim))
    # inner radius of the hot leg from the loop model (area of the segment)
    d = json.load(open(os.path.join(A.ROOT, "data", "primary", "loop1d.json")))
    r_pipe = math.sqrt(next(x for x in d["segments"] if x["name"] == "hot_leg")["area_m2"] / math.pi)
    dens = FX.wpp(hero_pos, cam, lens)
    frame_h = float(np.linalg.norm(cam - hero_pos)) * (36.0 / 2 / lens) * 2
    R_h = 0.0105 * frame_h          # hero molecule width 4.2 R about 4.4 % of the frame height
    R_c = R_h * 0.82
    sims = np.linspace(2.31, 2.77, 80)
    line = np.array([tr.pos(x) for x in sims])

    def accept(q):
        dd = np.linalg.norm(q[:, None, :] - line[None, :, :], axis=2)
        j = dd.argmin(axis=1)
        near = dd[np.arange(len(q)), j]
        return (near < r_pipe * 0.72) & (q[:, 2] <= line[j, 2] + 0.0)

    lo, hi = line.min(axis=0) - 0.2, line.max(axis=0) + 0.2
    crowd = FX.Crowd("hot", lo, hi, 150, accept, flow=(1, 0, 0), seed=9, min_dist=R_c * 4.0)
    crowd.update(0.0, 0.0, R_h, lum=0.2, visible=FX.clear_line_of_sight(crowd.positions(0, 0), cam, hero_pos, R_h * 4.6))
    hero = FX.Hero("m1")
    hero.update(hero_pos, R_h, tr.temp_at(sim), cam, t=0.0, ring=0.0, halo=1.0, lift=min(0.6, 0.12 * np.linalg.norm(cam - hero_pos)))
    strip = primary_strip(sim)
    finish(name, rec, dict(caption=None, strip=strip,
                           hud=dict(circuit="Primary circuit", place="Hot leg", sim=sim, temp=tr.temp_at(sim), p=155.0, dec=1, clock=["slow motion", 5])))


# ---------------------------------------------------------------------------
# (b) relay 1: heat waves cross the tube wall, m2 appears in the crowd outside
# ---------------------------------------------------------------------------
def find_mat(*names):
    for n in names:
        m = A.bpy.data.materials.get(n)
        if m is not None:
            return m
    return A.bpy.data.materials.new("fx_fallback")


def t_relay1(name="b_relay1"):
    reset_fx()
    BLd = A.BP.NUC.BL
    r_o, wall = BLd.TUBE_OD / 2, BLd.TUBE_WALL
    r_i = r_o - wall
    pitch = 1.4 * BLd.TUBE_OD
    rec = base_rec(46.6)
    base = np.array(A.BP.NUC.HANDOFF)
    az0 = -62.0
    c_dir = np.array([math.cos(math.radians(az0)), math.sin(math.radians(az0)), 0.0])
    n_dir, w_dir, ax = -c_dir, np.cross([0, 0, 1.0], c_dir), np.array([0, 0, 1.0])
    tgt = base + w_dir * 0.0075 + np.array([0, 0, 0.004])
    cam = orbit(tgt, az0 + 12.0, 7.0, 0.15)
    lens = 62.0
    place_camera(rec, cam, tgt, lens, rig_scale=0.011, gain=0.8)
    rec["prof"], rec["rt"], rec["cher"], rec["look"], rec["exposure"] = "nuc", 0, 0.0, 0.0, -0.3
    A.set_frame(rec)
    A.BP.set_visibility(("zzz",), ())
    col = FX.fx_collection()
    steel = find_mat("nuc_tube_hi")
    cutm = find_mat("cut")
    L_t = 0.30
    P = lambda w_, n_, z_: base + w_dir * w_ + n_dir * n_ + ax * z_
    for k in (-1, 0, 1, 2):
        (sv, sf), (cv, cf) = FX.half_tube(P(k * pitch, 0, 0), w_dir, n_dir, ax, r_i, r_o, L_t)
        ob = FX.new_object(f"tube_{k}", col, steel, shadow=True)
        FX.set_mesh(ob, sv, sf)
        oc = FX.new_object(f"tubecut_{k}", col, cutm, shadow=False)
        FX.set_mesh(oc, cv, cf, smooth=False)
    # back rows (whole tubes, in the dark): they close the gaps between the cut tubes
    back = []
    for row, nn in ((1, pitch * 0.866), (2, pitch * 1.732)):
        for k in range(-3, 5):
            wk = (k + (0.5 if row % 2 else 0.0)) * pitch
            back.append((wk, nn))
    for wk, nn in back:
        (sv, sf), _ = FX.half_tube(P(wk, nn, 0), w_dir, n_dir, ax, r_i, r_o, L_t, back_only=False)
        ob = FX.new_object("tube_back", col, steel, shadow=False)
        FX.set_mesh(ob, sv, sf)
    frame_h = 0.15 * (36.0 / lens)
    R_h = 0.0112 * frame_h
    R_c = R_h * 0.8
    centers = np.array([k * pitch for k in (-1, 0, 1, 2)])
    # primary water inside the hero tube (dim crowd, orange-ish): local coordinates (w, n, z)
    def acc_in(q):
        rr = np.hypot(q[:, 0], q[:, 1])
        return (rr < r_i - 1.6 * R_c) & (q[:, 1] > R_c * 1.2)
    inside = FX.Crowd("in", (-r_i, 0.0, -0.07), (r_i, r_i, 0.07), 70, acc_in, flow=(0, 0, 1), seed=2, min_dist=R_c * 3.4)
    inside.P0 = np.array([P(*p) for p in inside.P0])
    inside.lo, inside.hi = np.array([0, 0, base[2] - 0.07]), np.array([0, 0, base[2] + 0.07])
    # secondary water in the gaps (boiling side)
    def acc_out(q):
        ok = q[:, 1] > R_c * 1.2
        for c in centers:
            ok &= np.hypot(q[:, 0] - c, q[:, 1]) > r_o + 1.5 * R_c
        return ok
    outside = FX.Crowd("out", (-pitch, 0.0, -0.07), (2.0 * pitch, 0.016, 0.07), 120, acc_out, flow=(0, 0, 1), seed=4, min_dist=R_c * 3.6)
    outside.P0 = np.array([P(*p) for p in outside.P0])
    outside.lo, outside.hi = np.array([0, 0, base[2] - 0.07]), np.array([0, 0, base[2] + 0.07])
    hero1 = P(-0.0016, R_h * 2.2, -0.004)
    hero2 = P(r_o + 0.0042, R_h * 2.2, 0.004)
    hide1 = FX.clear_line_of_sight(inside.positions(0, 0), cam, hero1, R_h * 4.2)
    hide2 = FX.clear_line_of_sight(outside.positions(0, 0), cam, hero2, R_h * 4.2)
    inside.update(0.0, 0.0, R_h, lum=0.2, visible=hide1)
    outside.update(0.0, 0.0, R_h, lum=0.2, visible=hide2)
    h1 = FX.Hero("m1")
    h1.update(hero1, R_h, 317.0, cam, ring=0.0, halo=1.0)
    h2 = FX.Hero("m2", wob0=-0.3, roll0=-0.1)
    h2.update(hero2, R_h, 283.0, cam, t=0.7, ring=0.9, halo=1.0, ring_lift=4.0)
    # boiling bubbles on the outer wall (rim only), none in front of the heroes
    rng = np.random.default_rng(6)
    def acc_b(q, r):
        loc = np.array([(q - base) @ w_dir, (q - base) @ n_dir])
        if loc[1] < r * 0.8 or loc[1] > 0.012:
            return False
        for c in centers:
            if np.hypot(loc[0] - c, loc[1]) < r_o + r * 0.9:
                return False
        for hp in (hero1, hero2):
            if np.linalg.norm(q - hp) < R_h * 6.0:
                return False
        return -pitch < loc[0] < 2 * pitch
    lo = P(-0.02, 0, -0.06)
    bp, br = FX.boil_bubbles(rng, 26, np.array([-0.02, 0.0, -0.06]), np.array([0.05, 0.012, 0.06]),
                             lambda q, r: acc_b(base + w_dir * q[0] + n_dir * q[1] + ax * q[2], r), 0.0003, 0.0011)
    bubbles = FX.Layer("bubbles", strength=3.0, col=col)
    parts = []
    wpx = FX.wpp(tgt, cam, lens)
    for q, r in zip(bp, br):
        c_w = P(*q)
        parts.append(FX.ring_mesh(c_w, cam, r, max(r * 0.16, 1.4 * wpx), FX.lin("#F7F3EA"), alpha=0.9, segs=40))
    bubbles.fill(*FX.merge(parts))
    # heat waves across the wall: arcs bowing toward +w, moving from the primary water to the secondary water
    wv = FX.Layer("heat_waves", strength=7.0, col=col)
    pls, wds, als = [], [], []
    lam = 0.0034
    x_a, x_b = -0.0045, r_o + 0.0045
    for ri, zk in enumerate(np.arange(-0.07, 0.075, 0.0085)):
        for j in range(5):
            s_ = x_a + ((ri * 0.37 * lam) % lam) + j * lam
            env = FX.smoothstep((s_ - x_a) / 0.003) * (1.0 - FX.smoothstep((s_ - (x_b - 0.003)) / 0.003))
            if env < 0.03:
                continue
            u = np.linspace(-1, 1, 14)
            pts = np.array([P(s_ + 0.0011 * (1 - uu * uu), 0.0, zk + uu * 0.0032 - 0.0) for uu in u])
            pls.append(pts)
            wds.append(5.2 * wpx)
            als.append(env * (1 - 0.35 * np.abs(u)))
    wv.fill(*FX.ribbons(pls, wds, als, FX.lin(FX.HEAT), cam, lift=0.0004))
    px1 = project(cam, tgt, lens, 0.0, hero1)
    px2 = project(cam, tgt, lens, 0.0, hero2)
    finish(name, rec, dict(caption="Another water molecule, on the other side", hero_px=[px1[:2], px2[:2]],
                           hud=dict(circuit="Secondary circuit", place="Tube bundle", sim=0.4, temp=283.0, p=68.0, dec=1, clock=["slow motion", 15])))


# ---------------------------------------------------------------------------
# (f, g) 3D CFD moments: mesh drawing itself, then field + streamlines
# ---------------------------------------------------------------------------
def cfd_scene(kind, stage):
    """kind 'vessel' or 'tower'; stage 'mesh' (half drawn) or 'field' (field + streamlines)."""
    reset_fx()
    mesh_dir = os.path.join(A.ROOT, "out", "mesh")
    if kind == "vessel":
        rec = base_rec(40.0)
        tgt = np.array([0.0, 0.0, -3.55])
        cam = orbit(tgt, -90.0, 3.0, 11.8)
        lens = 35.0
        place_camera(rec, cam, tgt, lens, shift=-0.03, rig_scale=1.8, gain=1.5)
        rec["prof"], rec["rt"], rec["cher"], rec["look"] = "nuc", 0, 0.05, 0.0
        ms = FX.MeshSlice(os.path.join(mesh_dir, "vessel_slice.json"), "U_mag", "vessel", "flow")
        sl = FX.Streamlines(os.path.join(A.ROOT, "data", "primary", "streamlines.json"), "vessel")
        px_e, px_s = 3.0, 3.0
        slab = ([0.0, 1.0, 0.0], [0.0, 0.0, 0.0], 0.9)
        label = "3D simulation · OpenFOAM · %.2f M cells" % (ms.cells_total / 1e6)
        legend = dict(kind="field_legend", title="Velocity", lo="0", hi="%.0f m/s" % ms.range[1], stops=FX.FLOW_RAMP, gamma=0.6)
        dash, period = 0.45, 1.9
    else:
        rec = base_rec(97.0)
        tgt = np.array([330.0 + 185.0 * math.cos(math.radians(20)), 170.0 + 185.0 * math.sin(math.radians(20)), 165.0])
        n_plane = np.array([-0.3420201433256687, 0.9396926207859084, 0.0])
        cam = tgt - n_plane * 560.0 + np.array([0, 0, 0.0])
        lens = 30.0
        place_camera(rec, cam, tgt, lens, shift=-0.02, rig_scale=60.0, gain=1.6)
        rec["prof"], rec["rt"], rec["cher"], rec["look"] = "tower", 1, 0.0, 1.0
        rec["reveal"] = {"nuclear": 1.0, "turbine": 1.0, "site": 1.0}
        ms = FX.MeshSlice(os.path.join(mesh_dir, "tower_slice.json"), "T_c", "tower", "temp")
        sl = FX.Streamlines(os.path.join(A.ROOT, "out", "cfd_tower", "streamlines.json"), "tower")
        px_e, px_s = 3.0, 3.6
        slab = (list(n_plane), [330.0, 170.0, -4.0], 45.0)
        label = "3D simulation · OpenFOAM · %.2f M cells · 55 min on 24 cores" % (ms.cells_total / 1e6)
        legend = dict(kind="field_legend", title="Air temperature", lo="15 °C (ambient)", hi="%.0f °C" % ms.range[1], stops=None)
        dash, period = 34.0, 90.0
    A.set_frame(rec)
    cam = np.array(cam)
    if kind == "vessel":
        # the vessel and its internals leave while the slice of the simulation is shown: the slice floats, holes are the solids
        for nm in VESSEL_PARTS:
            ob = A.bpy.data.objects.get(nm)
            if ob is not None:
                ob.hide_render = True
    if stage == "mesh":
        ms.update(cam, lens, sweep=0.55, px=px_e)
        sl.layer.hide()
        ms.field.hide()
    else:
        ms.update(cam, lens, sweep=1.0, field_alpha=1.0, px=px_e, edge_dim=0.22)
        sl.update(0.6, cam, lens, 0.95, dash=dash, period=period, px=px_s, speed_scale=0.6 if kind == "vessel" else 4.0, slab=slab)
    nm = {"vessel": "f", "tower": "g"}[kind]
    finish(f"{nm}_{kind}_{stage}", rec, dict(tag=label, tag_y=1350 - 118, draw=[legend] if stage == "field" else [],
                                              caption=None))


TESTS = {"vessel_mesh": lambda: cfd_scene("vessel", "mesh"), "vessel_field": lambda: cfd_scene("vessel", "field"),
         "tower_mesh": lambda: cfd_scene("tower", "mesh"), "tower_field": lambda: cfd_scene("tower", "field"), "relay1": lambda: t_relay1(), "follow": lambda: t_follow_strip(), "hp1d": lambda: t_hp1d(), "probe": lambda: t_probe(), "subchannel": t_subchannel, "wide2": t_wide, "fuel1d": t_fuel1d}


def run(a_ns, plan, names):
    global OUT, A, PLAN
    A, PLAN = a_ns, plan
    OUT = os.path.join(A.ROOT, "out", "video", "v2_tests")
    os.makedirs(OUT, exist_ok=True)
    sel = list(TESTS) if names == "all" else names.split(",")
    for n in sel:
        TESTS[n]()


def t_probe():
    reset_fx()
    from mathutils import Vector as V3
    rows = []
    for ob in A.bpy.data.objects:
        if ob.type != "MESH":
            continue
        bb = [ob.matrix_world @ V3(c) for c in ob.bound_box]
        lo = np.min([[v.x, v.y, v.z] for v in bb], axis=0)
        hi = np.max([[v.x, v.y, v.z] for v in bb], axis=0)
        cols = [c.name for c in ob.users_collection]
        near_hp = (hi[0] > 68 and lo[0] < 82 and hi[2] > 7 and lo[2] < 20 and abs(lo[1]) < 12)
        near_tower = (hi[0] > 262 and lo[0] < 400 and hi[1] > 100 and lo[1] < 240 and (hi - lo).max() < 400 and "site_" in " ".join(cols))
        if near_hp:
            rows.append(("HP", ob.name, [round(float(x), 1) for x in lo], [round(float(x), 1) for x in hi], cols))
        if near_tower and not near_hp:
            rows.append(("TW", ob.name, [round(float(x), 1) for x in lo], [round(float(x), 1) for x in hi], cols))
    for r in rows:
        print("[v2] obj", *r)


TESTS = {"vessel_mesh": lambda: cfd_scene("vessel", "mesh"), "vessel_field": lambda: cfd_scene("vessel", "field"),
         "tower_mesh": lambda: cfd_scene("tower", "mesh"), "tower_field": lambda: cfd_scene("tower", "field"), "relay1": lambda: t_relay1(), "follow": lambda: t_follow_strip(), "hp1d": lambda: t_hp1d(), "probe": lambda: t_probe(), "subchannel": t_subchannel, "wide2": t_wide, "fuel1d": t_fuel1d}


def run(a_ns, plan, names):
    global OUT, A, PLAN
    A, PLAN = a_ns, plan
    OUT = os.path.join(A.ROOT, "out", "video", "v2_tests")
    os.makedirs(OUT, exist_ok=True)
    sel = list(TESTS) if names == "all" else names.split(",")
    for n in sel:
        TESTS[n]()
