"""Video scene: the loop of build_loop.build_scene() + the molecule + camera and light rig driven by out/video/plan.json.

Run (see render_video.sh):
  blender -b --factory-startup -P blender/animate.py -- --frames 100,200,300 --raw out/video/test [--engine EEVEE|CYCLES]
          [--samples N] [--percent P] [--range A B] [--step K] [--skip-existing]
  blender -b --factory-startup -P blender/animate.py -- --check          (molecule hidden by a wall? writes out/video/occlusion.json)

Options of animate.py (the other flags are the ones of build_loop.py, e.g. --no-streams):
  --frames a,b,c       frame numbers to render        --range A B [--step K]   frame range (inclusive)
  --raw DIR            output folder (raw_<frame>.png, 8 bit)
  --engine NAME        CYCLES (default, OptiX + OIDN) or EEVEE
  --samples N          Cycles samples (default 24) or Eevee TAA samples (default 32)
  --percent P          resolution percentage (default 100 = 2160 x 2700)
  --cam tx,ty,tz,az,el,dist,lens --sim S   debug: render one still of the loop time S from a free camera
Everything is driven per frame from Python (no keyframes), so a frame never depends on the previous one.
"""
import json
import math
import os
import sys
import time

os.environ["PWR_NO_MAIN"] = "1"  # build_loop.py must not run its own main() when imported
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import bmesh  # noqa: E402
import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import build_loop as BL  # noqa: E402
import lib3d as L3  # noqa: E402
from pwr.geom import G, P  # noqa: E402

ROOT = L3.ROOT
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def opt(name, default=None):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


W, H = 2160, 2700
PLAN_PATH = os.path.join(ROOT, "out", "video", "plan.json")
STREAM_GLOW = 0.45   # the streamlines are dimmed: the molecule is always the brightest thing
STREAM_R = 0.009


# ---------------------------------------------------------------------------
# Streamlines of the vessel from the CFD (monkeypatch of build_loop.vessel_path)
# ---------------------------------------------------------------------------
def load_cfd_lines():
    d = json.load(open(os.path.join(ROOT, "out", "cfd", "streamlines.json")))
    lines = []
    for ln in d["lines"]:
        if ln["exit_outlet"] != 1 or not ln["seed"].startswith("inlet_1"):
            continue
        pts = [Vector(p) for p in ln["points"]]
        # resample every 0.04 m
        rs, acc = [pts[0]], 0.0
        tmp = [ln["temp_c"][0]]
        for i in range(1, len(pts)):
            acc += (pts[i] - pts[i - 1]).length
            if acc >= 0.04 or i == len(pts) - 1:
                rs.append(pts[i])
                tmp.append(ln["temp_c"][i])
                acc = 0.0
        lines.append((rs, tmp))
    return lines


def install_cfd_streams():
    lines = load_cfd_lines()
    used = set()

    def vessel_path(rnd, e_s, e_h, r_c, phi_c, phi_d, t_hot):
        best, best_c = None, 1e18
        for i, (pts, _t) in enumerate(lines):
            if i in used:
                continue
            c = (pts[0] - e_s).length_squared + (pts[-1] - e_h).length_squared
            if c < best_c:
                best, best_c = i, c
        used.add(best)
        pts, tmp = lines[best]
        d0, d1 = e_s - pts[0], e_h - pts[-1]
        n = len(pts)
        cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            cum.append(cum[-1] + (b - a).length)
        tot = cum[-1]
        out_p, out_t = [], []
        for i in range(n):
            w0 = 1.0 - L3.smoothstep(0.0, 0.7, cum[i])
            w1 = 1.0 - L3.smoothstep(0.0, 0.7, tot - cum[i])
            out_p.append(pts[i] + d0 * w0 + d1 * w1)
            out_t.append(BL.temp_norm(tmp[i]))
        return out_p, out_t

    BL.vessel_path = vessel_path


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
class Rig:
    pass


def make_emission(name, color_rgb, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color_rgb, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m, em


def make_fading_emission(name, color_rgb, rim=False, power=4.0):
    """Emission mixed with transparency by the Fac of a Mix Shader (set per frame): used by the flash and the shell."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color_rgb, 1.0)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    nt.links.new(geo.outputs["Incoming"], dot.inputs[1])
    ab = nt.nodes.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    nt.links.new(dot.outputs["Value"], ab.inputs[0])
    src = ab.outputs[0]  # 1 facing the camera, 0 on the silhouette
    if rim:  # thin shell: bright only where the surface is seen edge on
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(src, inv.inputs[1])
        src = inv.outputs[0]
    pwr = nt.nodes.new("ShaderNodeMath")
    pwr.operation = "POWER"
    pwr.inputs[1].default_value = power
    nt.links.new(src, pwr.inputs[0])
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "MULTIPLY"
    amp = nt.nodes.new("ShaderNodeValue")
    nt.links.new(pwr.outputs[0], pw.inputs[0])
    nt.links.new(amp.outputs[0], pw.inputs[1])
    nt.links.new(pw.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    try:
        m.surface_render_method = "BLENDED"  # Eevee: no dither noise on the glows
    except Exception:
        pass
    return m, em, amp


def icosphere(name, radius, subdiv):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    ob = L3.obj_from_bm(name, bm)
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    return ob


def build_video_scene(args_engine, samples):
    BL.CFG.update(stream_r=STREAM_R)
    install_cfd_streams()
    sc, hot, cross, cold, sg, pump = BL.build_scene()
    # dim the streamlines
    ob = bpy.data.objects.get("streamlines")
    if ob is not None:
        att = ob.data.attributes["glow"]
        vals = [STREAM_GLOW * v.value for v in att.data]
        att.data.foreach_set("value", vals)
    rig = Rig()
    rig.scene = sc
    # the molecule's own streamline (the whole loop), so that it always travels along a visible line
    trk = Track()
    st = BL.Streams(STREAM_R * 1.15)
    pts, tmp = [], []
    k = 0
    while k * 0.005 < trk.loop:
        p_, t_ = trk.at(k * 0.005)
        pts.append(p_)
        tmp.append(BL.temp_norm(t_))
        k += 1
    st.add(pts, tmp, glow=1.5)
    st.finish(L3.stream_material()).name = "molecule_line"
    # render settings: same look as the stills
    L3.setup_render(sc, BL.PAL, False, (W, H), samples)
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 15
    if args_engine == "EEVEE":
        sc.render.engine = "BLENDER_EEVEE"
        sc.eevee.taa_render_samples = samples
        try:
            sc.eevee.use_raytracing = True
        except Exception:
            pass
    # camera
    cd = bpy.data.cameras.new("cam")
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 36.0
    cd.clip_start, cd.clip_end = 0.05, 400.0
    rig.cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(rig.cam)
    sc.camera = rig.cam
    # lights: the color test rig built around the origin, parented to an empty that follows the aim point
    n0 = set(bpy.data.objects.keys())
    L3.light_rig((0, 0, 0), -112.0, 1.0, None, 1.4)
    lights = [bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in n0]
    rig.lights = [(lt, lt.data.energy, lt.data.size, lt.data.size_y) for lt in lights]
    rig.empty = bpy.data.objects.new("light_rig", None)
    sc.collection.objects.link(rig.empty)
    for lt in lights:
        lt.parent = rig.empty
    n1 = set(bpy.data.objects.keys())
    L3.area_light("fill_cam", Vector((0, 0, 5)), Vector((0, 0, 0)), 6.0, 450 * 1.4, (0.9, 0.94, 1.0), 6.0)
    rig.fill_cam = bpy.data.objects["fill_cam"]
    rig.fill_energy = 450 * 1.4
    # molecule
    rig.mol = icosphere("molecule", 1.0, 3)
    m, em = make_emission("molecule", L3.hex_lin(P("molecule")), 12.0)
    rig.mol.data.materials.append(m)
    rig.mol_em = em
    rig.white = L3.hex_lin(P("molecule"))
    rig.magenta = L3.hex_lin(P("n16_event"))
    rig.flash = icosphere("flash", 1.0, 3)
    fm, fem, famp = make_fading_emission("flash", rig.magenta, rim=False, power=2.5)
    fem.inputs["Strength"].default_value = 6.0
    rig.flash.data.materials.append(fm)
    rig.flash_amp = famp
    rig.flash.hide_render = True
    rig.shell = icosphere("shell", 1.0, 5)
    sm, sem, samp = make_fading_emission("shell", L3.hex_lin("#FF8AC8"), rim=True, power=7.0)
    sem.inputs["Strength"].default_value = 14.0
    rig.shell.data.materials.append(sm)
    rig.shell_amp = samp
    rig.shell.hide_render = True
    # trail
    tm = L3.stream_material()
    rig.trail_mat = tm
    me = bpy.data.meshes.new("trail")
    rig.trail = bpy.data.objects.new("trail", me)
    sc.collection.objects.link(rig.trail)
    me.materials.append(tm)
    return rig


# ---------------------------------------------------------------------------
# Per frame
# ---------------------------------------------------------------------------
class Track:
    """Molecule path as a function of loop time (same Catmull-Rom as video_plan.py) for the trail."""

    def __init__(self):
        mp = json.load(open(os.path.join(ROOT, "out", "molecule_path.json")))
        self.loop = mp["loop_time_s"]
        self.dt = mp["dt_s"]
        cols = {k: i for i, k in enumerate(mp["columns"])}
        self.pos = [Vector(s[1:4]) for s in mp["samples"]]
        self.temp = [s[cols["temp_c"]] for s in mp["samples"]]

    def at(self, s):
        n = len(self.pos)
        u = (s % self.loop) / self.dt
        i = int(math.floor(u))
        w = u - i
        p = [self.pos[(i + k) % n] for k in (-1, 0, 1, 2)]
        pos = 0.5 * ((2 * p[1]) + (-p[0] + p[2]) * w + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * w * w + (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * w ** 3)
        t0, t1 = self.temp[i % n], self.temp[(i + 1) % n]
        return pos, t0 + (t1 - t0) * w


def lift_of(cam, m):
    """Distance the molecule is drawn closer to the camera (same screen size) so a cut face that lies a little in front of the path never hides it."""
    return min(0.6, 0.12 * (cam - m).length)


def set_trail(rig, track, sim_head, length_m, radius, cam=None, glow=2.6):
    """Tapered comet tube behind the molecule, colored by temperature, fading to nothing at the tail."""
    # walk back along the path by arclength
    pts, tmps = [], []
    p, t = track.at(sim_head)
    pts.append(p)
    tmps.append(t)
    s, acc, step = sim_head, 0.0, 0.004
    while acc < length_m and len(pts) < 400:
        s -= step
        p2, t2 = track.at(s)
        acc += (p2 - pts[-1]).length
        pts.append(p2)
        tmps.append(t2)
    if cam is not None:
        pts = [p_ + (cam - p_).normalized() * lift_of(cam, p_) for p_ in pts]
    n = len(pts)
    sides = 8
    verts, faces, cols, fades = [], [], [], []
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = max(cum[-1], 1e-6)
    nrm = None
    for i in range(n):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        tg = (b - a)
        tg = tg.normalized() if tg.length > 1e-9 else Vector((1, 0, 0))
        if nrm is None:
            ref = Vector((0, 0, 1)) if abs(tg.z) < 0.9 else Vector((1, 0, 0))
            nrm = tg.cross(ref).normalized()
        nrm = (nrm - tg * nrm.dot(tg)).normalized()
        bi = tg.cross(nrm)
        k = cum[i] / total
        r = radius * (1.0 - k) ** 0.8 * 0.7
        c = BL.temp_color_lin(BL.temp_norm(tmps[i]))
        for j in range(sides):
            ang = 2 * math.pi * j / sides
            verts.append(pts[i] + (nrm * math.cos(ang) + bi * math.sin(ang)) * r)
            cols.extend((*c, 1.0))
            fades.append((1.0 - k) ** 1.3)
    for i in range(n - 1):
        for j in range(sides):
            j2 = (j + 1) % sides
            faces.append((i * sides + j, i * sides + j2, (i + 1) * sides + j2, (i + 1) * sides + j))
    me = rig.trail.data
    me.clear_geometry()
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    for name, typ in (("temp_col", "FLOAT_COLOR"), ("fade", "FLOAT"), ("glow", "FLOAT")):
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
    a = me.attributes.new("temp_col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", cols)
    a = me.attributes.new("fade", "FLOAT", "POINT"); a.data.foreach_set("value", fades)
    a = me.attributes.new("glow", "FLOAT", "POINT"); a.data.foreach_set("value", [glow] * len(verts))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))


def set_frame(rig, track, pl, f):
    fr = pl["frames"]
    sc = rig.scene
    cam = Vector(fr["cam"][f])
    tgt = Vector(fr["tgt"][f])
    rig.cam.location = cam
    L3.look_at(rig.cam, tgt)
    rig.cam.data.lens = fr["lens"][f]
    # lights follow the aim point; scale = softbox size, power scales with its square (same irradiance)
    ls = fr["lscale"][f]
    az = math.degrees(math.atan2(cam.y - tgt.y, cam.x - tgt.x))
    rig.empty.location = tgt
    rig.empty.rotation_euler = (0, 0, math.radians(az + 112.0))
    rig.empty.scale = (ls, ls, ls)
    for lt, e, sx, sy in rig.lights:
        lt.data.energy = e * ls * ls
    rig.fill_cam.location = cam * 0.5 + tgt * 0.5
    L3.look_at(rig.fill_cam, tgt)
    rig.fill_cam.data.size = rig.fill_cam.data.size_y = 6.0 * ls
    rig.fill_cam.data.energy = rig.fill_energy * ls * ls
    # molecule
    m0 = Vector(fr["mol"][f])
    lift = lift_of(cam, m0)
    m = m0 + (cam - m0).normalized() * lift
    r = fr["mr"][f] * ((cam - m0).length - lift) / (cam - m0).length
    state = fr["state"][f]
    fb, fd = fr["fb"][f], fr["fd"][f]
    rig.mol.location = m
    rig.mol.scale = (r, r, r)
    mix = 1.0 if state else 0.0
    col = [rig.white[i] * (1 - mix) + rig.magenta[i] * mix for i in range(3)]
    boost = 1.0 + 1.6 * max(fb, fd)
    rig.mol_em.inputs["Color"].default_value = (*col, 1.0)
    rig.mol_em.inputs["Strength"].default_value = 12.0 * boost
    # birth / decay flash: magenta halo around the molecule
    fl = max(fb, fd)
    if fl > 0.003:
        rig.flash.hide_render = False
        k = 1.5 + 1.8 * (1 - fl)
        rig.flash.location = m + (cam - m).normalized() * (r * k * 0.7)  # nudged toward the camera so walls do not clip it
        rig.flash.scale = (r * k, r * k, r * k)
        rig.flash_amp.outputs[0].default_value = 0.9 * fl
    else:
        rig.flash.hide_render = True
    # gamma shell: one thin expanding sphere after the decay
    sa = fr["shell_a"][f]
    if sa > 0.003:
        rig.shell.hide_render = False
        age = fr["shell"][f]
        rad = 0.2 + 1.3 * (1 - math.exp(-age * 3.5))
        rig.shell.location = rig.shell_center
        rig.shell.scale = (rad, rad, rad)
        rig.shell_amp.outputs[0].default_value = 4.0 * sa ** 1.5
    else:
        rig.shell.hide_render = True
    # trail: constant length on screen (px_len px of the frame height)
    d = (cam - m0).length
    tv = (36.0 / 2.0) / fr["lens"][f]
    world_per_px = d * tv / (H / 2.0)
    set_trail(rig, track, fr["sim"][f], 230.0 * world_per_px, r, cam)


def render_frames(rig, track, pl, frames, raw, skip, name=None):
    sc = rig.scene
    os.makedirs(raw, exist_ok=True)
    meta = pl["meta"]
    # the shell stays at the decay position of the molecule (the gamma is emitted there)
    ev = meta["events"]["n16_decay"]
    rig.shell_center = track.at(ev)[0]
    cmap = [[L3.l2s(c) for c in BL.temp_color_lin(i / 255)] for i in range(256)]
    json.dump(cmap, open(os.path.join(ROOT, "out", "video", "colormap.json"), "w"))
    t_all = time.time()
    n = 0
    for f in frames:
        path = os.path.join(raw, name or f"raw_{f:04d}.png")
        if skip and os.path.exists(path):
            continue
        set_frame(rig, track, pl, f)
        sc.render.filepath = path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        n += 1
        print(f"[animate] frame {f} ({f / pl['meta']['fps']:.2f}s) {time.time() - t0:.2f}s", flush=True)
    if n:
        print(f"[animate] {n} frames, {(time.time() - t_all) / n:.2f}s per frame", flush=True)


def check_occlusion(rig, track, pl):
    """For every frame: is a wall between the camera and the molecule? (streamlines, trail, volumes are ignored)"""
    sc = rig.scene
    ignore = {"streamlines", "molecule_line", "trail", "molecule", "flash", "shell", "cherenkov"}
    # hide the helper objects from the ray cast (hide_viewport removes them from the evaluated depsgraph)
    for nm in ("molecule", "flash", "shell", "trail"):
        bpy.data.objects[nm].hide_viewport = True
    rig.shell_center = Vector((0, 0, 0))
    dg = bpy.context.evaluated_depsgraph_get()
    fr = pl["frames"]
    res = []
    for f in range(pl["meta"]["n"]):
        cam = Vector(fr["cam"][f])
        m = Vector(fr["mol"][f])
        m = m + (cam - m).normalized() * lift_of(cam, m)
        d = (m - cam)
        dist = d.length
        dirn = d.normalized()
        o = cam.copy()
        remaining = dist - 0.03
        who = None
        for _ in range(8):
            ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, dirn, distance=remaining)
            if not ok:
                break
            if ob.name in ignore:
                step = (loc - o).length + 1e-3
                o = loc + dirn * 1e-3
                remaining -= step
                if remaining <= 0:
                    break
                continue
            who = ob.name
            break
        res.append(who)
        if f % 200 == 0:
            print("[check]", f, who, flush=True)
    out = os.path.join(ROOT, "out", "video", "occlusion.json")
    json.dump(res, open(out, "w"))
    n_hidden = sum(1 for r in res if r)
    print(f"[check] frames with a wall between camera and molecule: {n_hidden} / {len(res)}")
    return res


def main():
    engine = opt("--engine", "CYCLES").upper()
    samples = int(opt("--samples", 24 if engine == "CYCLES" else 32))
    rig = build_video_scene(engine, samples)
    track = Track()
    if "--cam" in ARGV:  # free camera still of a given loop time
        v = [float(x) for x in opt("--cam").split(",")]
        s = float(opt("--sim", 0.0))
        pl = free_plan(v, s, track)
        rig.shell_center = track.at(pl["meta"]["events"]["n16_decay"])[0]
        render_frames(rig, track, pl, [0], opt("--raw", os.path.join(ROOT, "out", "video", "test")), False)
        return
    if "--poster" in ARGV:  # landscape overview for the poster (the title text is added by compose.py)
        sc = rig.scene
        sc.render.resolution_x, sc.render.resolution_y = 2400, 1256
        sc.render.resolution_percentage = 100
        az, el, dist, lens = -84.0, 52.0, 56.0, 85.0
        tgt = Vector((6.2, -2.0, 9.6))
        right = Vector((-math.sin(math.radians(az)), math.cos(math.radians(az)), 0.0))
        tgt = tgt - right * 10.5  # the loop sits on the right, the title on the left
        s_loop = float(opt("--sim", 4.7))
        pl = free_plan(list(tgt) + [az, el, dist, lens], s_loop, track)
        pl["frames"]["mr"] = [(Vector(pl["frames"]["mol"][0]) - Vector(pl["frames"]["cam"][0])).length * (18.0 / lens) * 22.0 / (1256 / 2.0)]
        pl["frames"]["fb"] = pl["frames"]["fd"] = [0.0]
        pl["frames"]["shell_a"] = [0.0]
        pl["frames"]["state"] = [0]
        rig.shell_center = track.at(pl["meta"]["events"]["n16_decay"])[0]
        render_frames(rig, track, pl, [0], os.path.dirname(opt("--poster")), False, name=os.path.basename(opt("--poster")))
        return
    pl = json.load(open(PLAN_PATH))
    rig.scene.render.resolution_percentage = int(opt("--percent", 100))
    if "--check" in ARGV:
        check_occlusion(rig, track, pl)
        return
    if opt("--frames"):
        frames = [int(x) for x in opt("--frames").split(",")]
    else:
        a, b = (int(opt("--range")), int(ARGV[ARGV.index("--range") + 2])) if opt("--range") else (0, pl["meta"]["n"] - 1)
        frames = list(range(a, b + 1, int(opt("--step", 1))))
    render_frames(rig, track, pl, frames, opt("--raw", os.path.join(ROOT, "out", "video", "raw")), "--skip-existing" in ARGV)


def free_plan(v, s, track):
    """One frame plan for a free camera (tx, ty, tz, az, el, dist, lens) at loop time s."""
    tgt = Vector(v[:3])
    az, el, dist, lens = map(float, v[3:7])
    cam = tgt + Vector((math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(az)) * math.cos(math.radians(el)),
                        math.sin(math.radians(el)))) * dist
    pos, temp = track.at(s)
    tvv = 18.0 / lens
    mr = (pos - cam).length * tvv * 19.0 / (H / 2.0)
    ev = json.load(open(os.path.join(ROOT, "out", "molecule_path.json")))["events"]
    evd = {e["name"]: e["t_s"] for e in ev}
    st = 1 if evd["n16_birth"] <= s < evd["n16_decay"] else 0
    age = float(opt('--age', (s - evd['n16_decay']) * 3.0))
    fb = max(0.0, 1.0 - abs(s - evd["n16_birth"]) * 3.0)
    fd = max(0.0, 1.0 - abs(s - evd["n16_decay"]) * 3.0)
    pl = dict(meta=dict(fps=30, n=1, events=evd), frames=dict(
        cam=[list(cam)], tgt=[list(tgt)], lens=[lens], lscale=[min(max(0.30 + 0.026 * dist, 0.5), 1.75)], mol=[list(pos)],
        mr=[mr], state=[st], fb=[fb], fd=[fd], shell=[max(age, 0.0)], shell_a=[max(0.0, 1.0 - age / 0.9) if 0 <= age <= 0.9 else 0.0],
        sim=[s]))
    return pl


main()
