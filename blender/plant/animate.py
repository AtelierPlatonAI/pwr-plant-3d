"""Whole plant film scene: build_plant() + molecules, trails, relay pulse, module rigs, driven per frame by out/video/plan.json.

Run (see render_video.sh):
  blender -b --factory-startup -P blender/plant/animate.py -- --frames 100,200 --raw out/video/test [--percent 40] [--samples 16]
  blender -b --factory-startup -P blender/plant/animate.py -- --range A B [--step K] --raw out/video/raw [--skip-existing]
  blender -b --factory-startup -P blender/plant/animate.py -- --check          molecule hidden by a wall? (out/video/occlusion.json)
  blender -b --factory-startup -P blender/plant/animate.py -- --poster out/video/poster_raw.png
Everything is driven per frame from Python (no keyframes): a frame never depends on the previous one, so any range can be rendered
by any instance. Code and comments in English.
"""
import json
import math
import os
import sys
import time

os.environ["PLANT_NO_MAIN"] = "1"    # build_plant.py must not run its own main()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
from mathutils import Quaternion, Vector  # noqa: E402

import build_plant as BP  # noqa: E402
import common as C  # noqa: E402
import lib3d as L3  # noqa: E402
from tracks import load_tracks  # noqa: E402
import film_fx as FF  # noqa: E402
import film_liquid as LQ  # noqa: E402
import fx as FX_  # noqa: E402
import numpy as np_  # noqa: E402
import types  # noqa: E402

ROOT = C.ROOT
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def opt(name, default=None):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


W, H = 2160, 2700
SENSOR_H = 36.0
PLAN_PATH = os.environ.get("PLAN_JSON") or os.path.join(ROOT, "out", "video", "plan.json")
TRACKS = load_tracks()
SLOT = {"m1": 0, "m2": 1, "m3": 2}
MOL_FRAC = 0.015            # diameter of the molecule point, as a fraction of the frame height
RIM_VAPOR, RIM_DROP = 2.0, 1.6
TRAIL_PX = 150.0            # length of the comet trail on screen (px of the 2700 px frame)
OTHER_LOOP = ["sg_loop", "pump_loop", "pipes_loop", "supports_loop", "pressurizer", "surge_line", "deck", "compartment_walls"]
GROUND_PREFIX = ("ground_platform", "site_apron", "site_roads", "tower_apron", "cw_trench", "hall_floor")
FILL_GHOST = ("fill_insert_sheet_18", "fill_insert_sheet_19")      # the sheets the film runs on, ghosted in the fill close-up
OTHER_LOOP_FADE = (16.2, 17.9)   # loops 2 to 4 dissolve while the dive enters the containment
NO_INTERIORS = ("nuclear_interior", "nuclear_detail", "turbine_interior", "turbine_detail", "turbine_rotor", "loop1")
PROFILE_HIDE = {
    "ext": NO_INTERIORS,
    "all": (),
    "inner": ("nuclear_exterior", "turbine_exterior", "site_plume"),
    "nuc": ("nuclear_exterior", "turbine_", "site_"),                  # containment close-ups: nothing of the other modules
    "fill": ("nuclear_", "turbine_", "site_plume", "loop1"),           # tower fill close-up: nothing else is rendered
    "turb": ("nuclear_", "turbine_exterior", "site_", "loop1"),        # turbine hall close-ups (HP turbine to the condenser)
    "tower": ("nuclear_", "turbine_exterior", "site_plume"),
    "plume": ("nuclear_", "turbine_exterior"),                        # the tower with its plume (the hero rises in it)
    "relay1": (), "relay2": (),                                          # hand-built scenes: everything else is hidden (set_profile)
}
ST = {}      # handles


def log(*a):
    print(f"[animate {time.time() - ST.get('t0', time.time()):7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
def emission_mat(name, hexc, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*L3.hex_lin(hexc), 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m, em


def ico(name, subdiv, col):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob.visible_shadow = False
    return ob


def make_module_rigs():
    """Light linking sets: nuclear, turbine and site interiors each get their own copy of the studio rig, so that the reveal can
    light the circuits one after the other. After the reveal the original rig lights everything (BP receivers) and the copies are off."""
    recv = {}
    for mod in ("nuclear", "turbine", "site"):
        col = bpy.data.collections.new(f"recv_{mod}")
        recv[mod] = col
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        names = [c.name for c in ob.users_collection]
        base = not any(n.split("_")[0] in BP.MODULES for n in names)
        for mod in recv:
            if any(n.startswith(mod + "_") and n.endswith(("_interior", "_detail", "_rotor")) for n in names) or (mod == "nuclear" and base):
                recv[mod].objects.link(ob)
    BP.link_rig_to_interiors(True)
    ST["recv"] = recv
    ST["recv_all"] = bpy.data.collections["plant_interior_receivers"]
    sets = {"nuclear": [bpy.data.objects[n] for n in BP.RIG_NAMES]}
    col = BP.STATE["rig_collection"]
    for mod in ("turbine", "site"):
        obs = []
        for n in BP.RIG_NAMES:
            src = bpy.data.objects[n]
            ld = src.data.copy()
            ld.name = f"{n}_{mod}"
            ob = bpy.data.objects.new(ld.name, ld)
            col.objects.link(ob)
            ob.visible_camera = False
            ob.light_linking.receiver_collection = recv[mod]
            obs.append(ob)
        sets[mod] = obs
    ST["rig_sets"] = sets


def make_molecules():
    mols = [BP.STATE["molecules"][0], BP.STATE["molecules"][1], BP.Molecule(tag="_c")]
    tm = L3.stream_material()
    ST["trails"] = []
    col = bpy.data.collections.new("plant_trails")
    bpy.context.scene.collection.children.link(col)
    for i in range(3):
        me = bpy.data.meshes.new(f"trail{i}")
        ob = bpy.data.objects.new(f"trail{i}", me)
        col.objects.link(ob)
        me.materials.append(tm)
        ob.visible_shadow = False
        ST["trails"].append(ob)
    # dark thin outline of the molecule: an inverted hull seen from inside (a dark disc behind the bright core), so that the point
    # also reads on light backgrounds (tubes, plume fog)
    om = bpy.data.materials.new("mol_outline")
    om.use_nodes = True
    bsdf = om.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.004, 0.005, 0.007, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    om.use_backface_culling = True
    ST["outline"] = []
    for i in range(3):
        ob = ico(f"mol_outline{i}", 3, col)
        ob.data.flip_normals()
        ob.data.materials.append(om)
        ob.hide_render = True
        ST["outline"].append(ob)
    # darker condenser and heater tube steel: the molecule and its rim must read on it
    for mt in bpy.data.materials:
        if mt.name.startswith("tube_steel") and mt.use_nodes:
            b = mt.node_tree.nodes.get("Principled BSDF")
            if b is not None:
                b.inputs["Base Color"].default_value = (0.035, 0.042, 0.052, 1.0)
                b.inputs["Roughness"].default_value = 0.42
    pm, pem = emission_mat("pulse", C.PLANT["heat_relay"], 22.0)
    ST["pulse"] = ico("pulse", 3, col)
    ST["pulse"].data.materials.append(pm)
    ST["pulse"].hide_render = True
    ST["pulse_em"] = pem
    ST["mols"] = mols
    for m in mols:
        m.hide(True)


def build():
    ST["t0"] = time.time()
    samples = int(opt("--samples", 64))
    R = BP.build_plant("exterior", samples=samples, res=(W, H))
    sc = bpy.context.scene
    sc.render.resolution_percentage = int(opt("--percent", 100))
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 15
    sc.render.dither_intensity = 1.0
    ST["sc"], ST["cam"] = sc, BP.STATE["cam"]
    make_molecules()
    make_module_rigs()
    prepare_fades()
    ST["rotors"] = [(ob, ob.rotation_euler.copy()) for ob in bpy.data.collections["turbine_rotor"].objects]
    ST["samples"] = samples
    ST["cur_prof"] = None
    ST["cur_cher"] = None
    ST["cur_rt"] = None
    ST["cur_shadows"] = None
    ST["cur_recv"] = None
    ST["film"] = FF.FilmFX(types.SimpleNamespace(**globals()))
    log("scene ready")
    return R


def prepare_fades():
    """Reveal objects (module shells) and the other loops get the dithered fade material and a 'fade' property."""
    BP.prepare_reveal()
    ST["shells"] = {}
    for mod in ("nuclear", "turbine", "site"):
        col = bpy.data.collections.get(f"{mod}_exterior_removable")
        ST["shells"][mod] = [o for o in col.all_objects if o.type == "MESH"] if col else []
    others = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(tuple(OTHER_LOOP))]
    for ob in others:
        if "fade" not in ob:
            ob["fade"] = 0.0
            for slot in ob.material_slots:
                if slot.material is not None:
                    slot.material = BP._fade_material(slot.material)
    ST["others"] = others
    # ground slabs fade out while the camera looks down at the buried cooling pipe (shot 8), then come back
    ground = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(GROUND_PREFIX) and "removable" not in o.name]
    for ob in ground:
        if "fade" not in ob:
            ob["fade"] = 0.0
            for slot in ob.material_slots:
                if slot.material is not None:
                    slot.material = BP._fade_material(slot.material)
    ST["ground"] = ground
    fill = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(FILL_GHOST)]
    for ob in fill:
        if "fade" not in ob:
            ob["fade"] = 0.0
            for slot in ob.material_slots:
                if slot.material is not None:
                    slot.material = BP._fade_material(slot.material)
    ST["fill"] = fill
    log(f"shells {sum(len(v) for v in ST['shells'].values())}, other loop objects {len(others)}")


# ---------------------------------------------------------------------------
# Per frame
# ---------------------------------------------------------------------------
def set_fades(rec):
    t = rec["t"]
    for mod, objs in ST["shells"].items():
        f = rec["reveal"][mod]
        for ob in objs:
            if ob.get("fade") != f:
                ob["fade"] = f
            gone = f >= 1.0
            if ob.hide_render != gone:
                ob.hide_render = gone
    f = rec["ofade"] if "ofade" in rec else min(max((t - OTHER_LOOP_FADE[0]) / (OTHER_LOOP_FADE[1] - OTHER_LOOP_FADE[0]), 0.0), 1.0)
    for ob in ST["others"]:
        ob["fade"] = f
        ob.hide_render = f >= 1.0 or rec["prof"] == "ext"
    for grp, key in ((ST["fill"], "ffade"), (ST["ground"], "gfade")):
        g = rec.get(key, 0.0)
        for ob in grp:
            if ob.get("fade") != g:
                ob["fade"] = g
            gone = g >= 1.0
            if ob.hide_render != gone:
                ob.hide_render = gone


def set_profile(rec):
    prof = rec["prof"]
    if prof != ST["cur_prof"]:
        if prof in ("relay1", "relay2"):
            BP.set_visibility(("zzz",), ())
        else:
            BP.set_visibility(None, PROFILE_HIDE[prof])
        ST["cur_prof"] = prof
        log("profile", prof)


def set_lights(rec):
    r = rec["rig"]
    cam = Vector(rec["cam"])
    tgt = Vector(rec["tgt"])
    d = cam - tgt
    az = math.degrees(math.atan2(d.y, d.x))
    layout = BP.rig_layout(tgt, az, r["scale"], cam)
    sets = ST["rig_sets"]
    mods = dict(zip(("nuclear", "turbine", "site"), r["mods"]))
    linked_all = r["linked_all"]
    recv = ST["recv_all"] if linked_all else ST["recv"]["nuclear"]
    for name, ob in zip(BP.RIG_NAMES, sets["nuclear"]):
        loc, aim, size, size_y, power = layout[name]
        ob.location = loc
        ob.rotation_euler = (Vector(aim) - loc).to_track_quat("-Z", "Y").to_euler("XYZ", ob.rotation_euler)
        ob.data.size, ob.data.size_y = size, size_y
        ob.data.energy = power * r["scale"] ** 2 * r["gain"] * mods["nuclear"] * r["on"]
        if ST["cur_recv"] != linked_all:
            ob.light_linking.receiver_collection = recv
    ST["cur_recv"] = linked_all
    for mod in ("turbine", "site"):
        for name, ob in zip(BP.RIG_NAMES, sets[mod]):
            on = (not linked_all) and mods[mod] > 0.0
            ob.hide_render = not on
            if not on:
                continue
            loc, aim, size, size_y, power = layout[name]
            ob.location = loc
            ob.rotation_euler = (Vector(aim) - loc).to_track_quat("-Z", "Y").to_euler("XYZ", ob.rotation_euler)
            ob.data.size, ob.data.size_y = size, size_y
            ob.data.energy = power * r["scale"] ** 2 * r["gain"] * mods[mod] * r["on"]


def set_camera(rec):
    cam = ST["cam"]
    cam.location = Vector(rec["cam"])
    L3.look_at(cam, Vector(rec["tgt"]))
    roll = rec.get("roll", 0.0)
    if abs(roll) > 1e-6:       # deliberate roll of the fission shot (about the viewing axis)
        cam.rotation_euler = (cam.rotation_euler.to_quaternion() @ Quaternion((0.0, 0.0, 1.0), math.radians(roll))).to_euler()
    cam.data.lens = rec["lens"]
    cam.data.shift_y = rec["shift"]
    c0, c1 = BP.clip_for(rec["dist"])
    cam.data.clip_start, cam.data.clip_end = min(c0, 0.5), c1     # never clip the road under the street camera
    if rec.get("fx", {}).get("fillfilm"):                          # fill close-up: the near clip plane is the cut plane of the sheet
        cam.data.clip_start = max(rec["dist"] - FF.FL.FILL_CUT, 0.05)


def track_trail(ob, name, sim, length_m, radius, cam, lift_fn):
    """Tapered comet tube behind the molecule along its path (by arclength), colored by temperature, fading to nothing at the tail."""
    tr = TRACKS[name]
    s_head = tr.s_at(sim)
    length_m = min(length_m, s_head)
    if length_m < 1e-6:
        ob.hide_render = True
        return
    ob.hide_render = False
    n = 28
    pts, tmps = [], []
    for i in range(n + 1):
        s = s_head - length_m * (i / n) ** 1.3
        pts.append(Vector(tr.pos_at_s(s)))
        tmps.append(tr.temp_at(tr.t_at_s(s)))
    pts = [p + (cam - p).normalized() * lift_fn(p) for p in pts]
    sides = 8
    verts, faces, cols, fades = [], [], [], []
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = max(cum[-1], 1e-9)
    nrm = None
    for i in range(n + 1):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, n)]
        tg = b - a
        tg = tg.normalized() if tg.length > 1e-12 else Vector((1, 0, 0))
        if nrm is None:
            ref = Vector((0, 0, 1)) if abs(tg.z) < 0.9 else Vector((1, 0, 0))
            nrm = tg.cross(ref).normalized()
        nrm = (nrm - tg * nrm.dot(tg))
        nrm = nrm.normalized() if nrm.length > 1e-9 else tg.orthogonal().normalized()
        bi = tg.cross(nrm)
        k = cum[i] / total
        r = radius * (1.0 - k) ** 0.8 * 0.55
        c = C.temp_color_lin(tmps[i])
        for j in range(sides):
            ang = 2 * math.pi * j / sides
            verts.append(pts[i] + (nrm * math.cos(ang) + bi * math.sin(ang)) * r)
            cols.extend((*c, 1.0))
            fades.append((1.0 - k) ** 1.4)
    for i in range(n):
        for j in range(sides):
            j2 = (j + 1) % sides
            faces.append((i * sides + j, i * sides + j2, (i + 1) * sides + j2, (i + 1) * sides + j))
    me = ob.data
    me.clear_geometry()
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    for nm in ("temp_col", "fade", "glow"):
        if nm in me.attributes:
            me.attributes.remove(me.attributes[nm])
    a = me.attributes.new("temp_col", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", cols)
    a = me.attributes.new("fade", "FLOAT", "POINT")
    a.data.foreach_set("value", fades)
    a = me.attributes.new("glow", "FLOAT", "POINT")
    a.data.foreach_set("value", [2.4] * len(verts))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))


def set_molecules(rec):
    cam = Vector(rec["cam"])
    lens = rec["lens"]
    tv = (SENSOR_H / 2.0) / lens
    drawn = set()
    for m in rec["mols"]:
        name = m["id"]
        i = SLOT[name]
        tr = TRACKS[name]
        sim = m["sim"]
        pos = Vector(tr.pos(sim))
        phase = tr.phase_at(sim)
        d = max((pos - cam).length, 1e-6)
        frac = MOL_FRAC * (0.8 if d > 300 else 1.0) * (1.2 if 84.0 <= rec["t"] <= 86.6 else 1.0) * m["vis"]
        mol = ST["mols"][i]
        mol.hide(False)
        k = min(0.6, 0.12 * d)                      # drawn a little closer to the camera at the same screen size
        p = pos + (cam - pos).normalized() * k
        r = frac * d * tv * (d - k) / d
        mol.core.location = p
        mol.core.scale = (r, r, r)
        ol = ST["outline"][i]
        ol.hide_render = m["vis"] < 0.3 or d > 120
        ol.location = p
        ol.scale = (r * 1.55,) * 3
        rim = 0.0
        if phase == 1:
            rim = RIM_VAPOR
        elif phase == 2:
            rim = RIM_DROP
        if m.get("drop") is not None and phase in (1, 2):
            rim = RIM_VAPOR + (RIM_DROP - RIM_VAPOR) * m["drop"]
        if d > 200:
            rim = min(rim, 1.7)                      # a thin rim only, the point is tiny in the overviews
        rim *= m.get("born", 1.0)
        mol.rim.location = p
        mol.rim.scale = (max(r * rim, 1e-7),) * 3
        mol.rim.hide_render = rim <= 0.05
        # trail
        wpp = d * tv / (H / 2.0)                     # world meters per frame pixel at the molecule

        def lift_fn(q, cam=cam):
            dd = (cam - q).length
            return min(0.6, 0.12 * dd)
        track_trail(ST["trails"][i], name, sim, TRAIL_PX * wpp * m["vis"] * (0.6 if m.get("lap") else 1.0), r, cam, lift_fn)
        drawn.add(i)
    for i in range(3):
        if i not in drawn:
            ST["mols"][i].hide(True)
            ST["outline"][i].hide_render = True
            ST["trails"][i].hide_render = True
    # relay pulse: one warm point crossing the wall from the old molecule to the new one
    pu = rec.get("pulse")
    ob = ST["pulse"]
    if pu:
        a = Vector(TRACKS[pu["src"]].pos(pu["src_sim"]))
        b = Vector(TRACKS[pu["dst"]].pos(pu["dst_sim"]))
        u = pu["u"]
        e = u * u * (3 - 2 * u)
        q = a + (b - a) * e
        d = max((q - cam).length, 1e-6)
        k = min(0.6, 0.12 * d)
        q = q + (cam - q).normalized() * (k + 0.004)
        env = math.sin(math.pi * u) ** 0.7
        r = 0.018 * d * tv * env * (d - k) / d
        ob.hide_render = r < 1e-7
        ob.location = q
        ob.scale = (max(r, 1e-7),) * 3
    else:
        ob.hide_render = True


def hide_v1_molecules():
    for i in range(3):
        ST["mols"][i].hide(True)
        ST["outline"][i].hide_render = True
        ST["trails"][i].hide_render = True
    ST["pulse"].hide_render = True


def set_rotors(rec):
    for ob, base in ST["rotors"]:
        ob.rotation_euler = (base.x + rec["rotor"], base.y, base.z)


def set_frame(rec):
    sc = ST["sc"]
    FX_.Hero.frame_lift = {k: {kk: np_.asarray(vv, float) for kk, vv in v.items()} for k, v in (rec.get("hl") or {}).items()}      # ring and halo lifts of the frame (clearance pass)
    set_profile(rec)
    set_fades(rec)
    BP.set_look(dict(exterior=rec["look"], glare=1.2, plume_drift=rec["drift"]))
    if ST["cur_cher"] != rec["cher"]:
        BP.set_cherenkov(rec["cher"])
        ST["cur_cher"] = rec["cher"]
    if ST["cur_rt"] != rec["rt"]:
        BP.set_raytracing(bool(rec["rt"]))
        ST["cur_rt"] = rec["rt"]
    sh = rec["shadows"]
    if ST["cur_shadows"] != (sh > 0):
        BP.set_lamp_shadows(True if sh > 0 else False)
        ST["cur_shadows"] = sh > 0
    if sh > 0:
        BP.set_lamp_shadows(sh, Vector(rec["cam"]))
    ex = rec.get("exposure", 0.0)
    if ST.get("cur_exposure") != ex:
        sc.view_settings.exposure = ex
        ST["cur_exposure"] = ex
    smp = rec.get("samples", 0) or ST["samples"]
    if ST.get("cur_samples") != smp:
        sc.eevee.taa_render_samples = smp
        ST["cur_samples"] = smp
    set_camera(rec)
    set_lights(rec)
    if "fx" in rec:
        hide_v1_molecules()
        ST["film"].frame(rec)
    else:
        set_molecules(rec)
    set_rotors(rec)
    sc.frame_set(1)


def render_frames(plan, frames, raw, skip):
    sc = ST["sc"]
    os.makedirs(raw, exist_ok=True)
    t_all = time.time()
    n = 0
    for f in frames:
        path = os.path.join(raw, f"raw_{f:04d}.png")
        if skip and os.path.exists(path):
            continue
        rec = plan["frames"][f]
        set_frame(rec)
        sc.render.filepath = path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        if LQ.ANCHORS:                                       # label anchors of the liquid looks (R10), read by the test composer
            json.dump(LQ.ANCHORS, open(path.replace(".png", ".anchors.json"), "w"))
            LQ.ANCHORS.clear()
        if rec.get("alt") and rec.get("xfade", 0.0) > 0.0:       # crossfade: the previous camera segment is rendered too and blended by compose.py
            alt = dict(rec)
            alt.update(rec["alt"])
            alt.pop("alt", None)
            set_frame(alt)
            sc.render.filepath = path.replace(".png", "_alt.png")
            bpy.ops.render.render(write_still=True)
        n += 1
        print(f"[animate] frame {f} ({f / plan['meta']['fps']:.2f}s) {time.time() - t0:.2f}s", flush=True)
    if n:
        print(f"[animate] {n} frames, {(time.time() - t_all) / n:.2f}s per frame", flush=True)


# ---------------------------------------------------------------------------
# Visibility check (ray cast from the camera to the molecule)
# ---------------------------------------------------------------------------
IGNORE_PREFIX = ("molecule", "mol_outline", "trail", "pulse", "stages_")
IGNORE_PARTS = ("shaft_cue", "v3_cond_tubes", "cherenkov", "bubble", "droplet", "water", "film", "plume", "template", "spray_cones")   # volumes and thin transparent details
CONTAINERS = ("steam_piping", "cw_pipes", "tower_risers", "tower_mains_laterals", "rotor_lp_a", "stator_vanes_lp_a", "steam_line_loop1", "rotor_hp", "stator_vanes_hp")   # pipes that hold the molecule: not walls in the report


def mirror_viewport():
    """Ray casts use the viewport visibility: copy the render visibility (collections and objects)."""
    for c in bpy.data.collections:
        c.hide_viewport = c.hide_render
    for ob in bpy.data.objects:
        ob.hide_viewport = ob.hide_render


def check_occlusion(plan):
    sc = ST["sc"]
    meta = plan["meta"]
    fr = plan["frames"]
    res = {}
    stats = {}
    last_state = None
    counts = {}
    for t0, t1, name in meta["follow"]:
        a, b = int(round(t0 * meta["fps"])), int(round(t1 * meta["fps"]))
        n = bad = 0
        who = {}
        for f in range(a, min(b, len(fr) - 1) + 1):
            rec = fr[f]
            ms = [m for m in rec["mols"] if m["id"] == name and not m.get("lap")]
            if not ms or ms[0]["vis"] < 0.5:
                continue
            state = (rec["prof"], tuple(sorted(rec["reveal"].items())), rec.get("gfade", 0) >= 1.0, rec.get("ffade", 0) >= 1.0, round(rec.get("ofade", 0.0), 1))
            set_profile(rec)
            set_fades(rec)
            if state != last_state:
                mirror_viewport()
                for nm in list(bpy.data.objects.keys()):
                    if nm.startswith(IGNORE_PREFIX):
                        bpy.data.objects[nm].hide_viewport = True
                last_state = state
                bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            cam = Vector(rec["cam"])
            m = ms[0]
            tr = TRACKS[name]
            pos = Vector(tr.pos(m["sim"]))
            pos = pos + (cam - pos).normalized() * min(0.6, 0.12 * (cam - pos).length)   # the molecule is drawn lifted toward the camera
            dirv = pos - cam
            dist = dirv.length
            if dist < 1e-4:
                continue
            dirn = dirv.normalized()
            o = cam.copy()
            remaining = dist - 1e-3 - 0.01 * dist
            hit = None
            for _ in range(6):
                ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, dirn, distance=remaining)
                if not ok:
                    break
                if ob.name.startswith(IGNORE_PREFIX) or any(k in ob.name for k in IGNORE_PARTS + CONTAINERS):
                    step = (loc - o).length + 1e-4
                    o = loc + dirn * 1e-4
                    remaining -= step
                    if remaining <= 0:
                        break
                    continue
                hit = ob.name
                break
            n += 1
            res[f] = hit
            if hit:
                bad += 1
                who[hit] = who.get(hit, 0) + 1
            if f % 100 == 0:
                print("[check]", name, f, hit, flush=True)
        stats[name] = dict(frames=n, hidden=bad, who=who)
        print(f"[check] {name}: {n} frames, wall between camera and molecule {bad} ({100 * bad / max(n, 1):.1f} %), blockers {who}", flush=True)
    json.dump(dict(stats=stats, frames=res), open(os.path.join(ROOT, "out", "video", "occlusion.json"), "w"))


# ---------------------------------------------------------------------------
# Camera optimizer: per follow frame, candidate orbit offsets (azimuth, elevation, distance scale) tested by ray casts, then a
# Viterbi pass picks a smooth sequence that keeps the molecule visible and stays close to the keyed camera.
# ---------------------------------------------------------------------------
DAZ = list(range(-88, 89, 8))
DEL = [-10.0, 0.0, 10.0, 25.0]
DSC = [1.0, 0.7, 0.5, 0.35]


def sph(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))


def blocked(sc, dg, cam, pos):
    dirv = pos - cam
    dist = dirv.length
    if dist < 1e-4:
        return False
    dirn = dirv.normalized()
    o = cam.copy()
    remaining = dist - 1e-3 - 0.01 * dist
    for _ in range(6):
        ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, dirn, distance=remaining)
        if not ok:
            return False
        if ob.name.startswith(IGNORE_PREFIX) or any(k in ob.name for k in IGNORE_PARTS):
            step = (loc - o).length + 1e-4
            o = loc + dirn * 1e-4
            remaining -= step
            if remaining <= 0:
                return False
            continue
        return True
    return False


def optimize(plan, only=None, stride=4):
    import numpy as np
    sc = ST["sc"]
    meta, fr = plan["meta"], plan["frames"]
    na, ne, nd = len(DAZ), len(DEL), len(DSC)
    out = {}
    last_state = None
    for t0, t1, name in meta["follow"]:
        if only and name != only:
            continue
        a, b = int(round(t0 * meta["fps"])), int(round(t1 * meta["fps"]))
        fs_all = []
        for f in range(a, min(b, len(fr) - 1) + 1):
            ms = [m for m in fr[f]["mols"] if m["id"] == name and not m.get("lap")]
            if ms and ms[0]["vis"] > 0.05:
                fs_all.append(f)
        if not fs_all:
            continue
        fs = fs_all[::stride]
        if fs[-1] != fs_all[-1]:
            fs.append(fs_all[-1])
        unary = np.zeros((len(fs), na, ne, nd))
        for k, f in enumerate(fs):
            rec = fr[f]
            state = (rec["prof"], tuple(sorted(rec["reveal"].items())), rec.get("gfade", 0) >= 1.0, rec.get("ffade", 0) >= 1.0)
            set_profile(rec)
            set_fades(rec)
            if state != last_state:
                mirror_viewport()
                for nm in list(bpy.data.objects.keys()):
                    if nm.startswith(IGNORE_PREFIX):
                        bpy.data.objects[nm].hide_viewport = True
                last_state = state
                bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            m = [m for m in rec["mols"] if m["id"] == name][0]
            pos0 = Vector(TRACKS[name].pos(m["sim"]))
            cam0 = Vector(rec["cam"])
            pos_t = Vector(rec["pos_t"])
            az0, el0, dist0 = rec["az"], rec["el"], rec["kdist"]
            for i, da in enumerate(DAZ):
                for j, de in enumerate(DEL):
                    e1 = min(max(el0 + de, -5.0), 80.0)
                    for l, ds in enumerate(DSC):
                        cam = pos_t + sph(az0 + da, e1) * (dist0 * ds)
                        dd = (cam - pos0).length
                        pos = pos0 + (cam - pos0).normalized() * min(0.6, 0.12 * dd)
                        if blocked(sc, dg, cam, pos):
                            unary[k, i, j, l] = 40.0
            if k % 100 == 0:
                print(f"[opt] {name} frame {f} clear candidates {int((unary[k] == 0).sum())}/{na * ne * nd}", flush=True)
        # deviation from the keyed camera and the Viterbi pass
        ia, ie, il = np.meshgrid(np.arange(na), np.arange(ne), np.arange(nd), indexing="ij")
        daz = np.array(DAZ)[ia]
        dev = (daz / 40.0) ** 2 + ((np.array(DEL)[ie]) / 25.0) ** 2 + (np.log(np.array(DSC)[il]) / 0.7) ** 2
        cost = unary[0] + dev
        back = []
        offs = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
        for k in range(1, len(fs)):
            best = np.full((na, ne, nd), 1e9)
            arg = np.zeros((na, ne, nd), dtype=np.int8)
            for oi, (dx, dy, dz) in enumerate(offs):
                shifted = np.full((na, ne, nd), 1e9)
                src = cost[max(0, -dx):na - max(0, dx), max(0, -dy):ne - max(0, dy), max(0, -dz):nd - max(0, dz)]
                shifted[max(0, dx):na - max(0, -dx), max(0, dy):ne - max(0, -dy), max(0, dz):nd - max(0, -dz)] = src
                c = shifted + 0.35 * (abs(dx) + abs(dy) + abs(dz))
                better = c < best
                best[better] = c[better]
                arg[better] = oi
            back.append(arg)
            cost = best + unary[k] + dev * 0.3
        # force the nominal camera at both ends of the follow (continuity with the keyed camera)
        ends = np.full((na, ne, nd), 1e6)
        i0, j0, l0 = DAZ.index(0), DEL.index(0.0), 0
        ends[i0, j0, l0] = 0.0
        idx = np.unravel_index(np.argmin(cost + ends), cost.shape)
        seq = [idx]
        for k in range(len(fs) - 2, -1, -1):
            dx, dy, dz = offs[int(back[k][idx])]
            idx = (idx[0] - dx, idx[1] - dy, idx[2] - dz)
            seq.append(idx)
        seq = seq[::-1]
        ok = sum(1 for k, s in enumerate(seq) if unary[k][s] == 0)
        print(f"[opt] {name}: {len(fs)} frames, clear after optimization {ok} ({100 * ok / len(fs):.1f} %)", flush=True)
        vals = np.array([[DAZ[q[0]], DEL[q[1]], math.log(DSC[q[2]])] for q in seq])
        for f in fs_all:       # linear interpolation for the frames that were skipped
            v = [float(np.interp(f, fs, vals[:, c])) for c in range(3)]
            out[f] = [v[0], v[1], math.exp(v[2])]
    name_out = "cam_adjust.json" if not only else f"cam_adjust_{only}.json"
    json.dump(out, open(os.path.join(ROOT, "out", "video", name_out), "w"))


def free_stills(plan):
    sc = ST["sc"]
    rec0 = plan["frames"][int(float(opt("--t", 80.0)) * 30)]
    raw = opt("--raw", os.path.join(ROOT, "out", "video", "test"))
    os.makedirs(raw, exist_ok=True)
    for i, spec in enumerate(opt("--free").split(";")):
        v = [float(x) for x in spec.split(",")]
        rec = json.loads(json.dumps(rec0))
        tgt = Vector(v[:3])
        az, el, dist, lens = math.radians(v[3]), math.radians(v[4]), v[5], v[6]
        cam = tgt + Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist
        rec.update(cam=list(cam), tgt=list(tgt), lens=lens, shift=0.0, dist=dist, prof=opt("--prof", "tower"), look=float(opt("--look", 0.0)),
                   mols=[], pulse=None)
        rec["rig"].update(scale=dist * 0.07, gain=float(opt("--gain", 1.6)))
        rec["rig"].update(mods=[1, 1, 1], linked_all=1)
        set_frame(rec)
        sc.render.filepath = os.path.join(raw, f"free_{i}.png")
        bpy.ops.render.render(write_still=True)
        log("free still", i)


def poster(path):
    """Landscape overview for the poster (the texts are added by compose.py): reveal done, three molecules, plume."""
    sc = ST["sc"]
    sc.render.resolution_x, sc.render.resolution_y = 2400, 1256
    sc.render.resolution_percentage = 100
    plan = json.load(open(PLAN_PATH))
    fin = next(s_ for s_ in plan["meta"]["shots"] if s_["name"] == "final")      # default: 2 s into the final wide shot (three loops lit)
    rec = json.loads(json.dumps(plan["frames"][int(opt("--poster-frame", int((fin["t0"] + 2.0) * plan["meta"]["fps"])))]))
    tgt = Vector((250.0, 100.0, C.GRADE_Z + 70.0))
    cam = tgt + Vector((math.cos(math.radians(-84)) * 640.0, math.sin(math.radians(-84)) * 640.0, 190.0))
    rec["cam"], rec["tgt"], rec["lens"], rec["shift"], rec["dist"] = list(cam), list(tgt), 30.0, 0.0, (cam - tgt).length
    set_frame(rec)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    log("poster", path)


def check_walls(plan):
    """Camera report (spec round 2): per shot, the walls crossed by the camera path (ray casts between the camera positions of consecutive
    frames of a camera segment) and the percentage of frames where the hero is not behind a wall. Writes out/video/cam_walls.json."""
    sc = ST["sc"]
    meta, fr = plan["meta"], plan["frames"]
    out = {}
    last_state = None
    for sh in meta["shots"]:
        a, b = int(round(sh["t0"] * meta["fps"])), min(int(round(sh["t1"] * meta["fps"])), len(fr) - 1)
        if sh["fx"] in ("relay", "fuel1d", "hp1d", "cfd", "sub", "fuelctx", "none") and sh["scale"] != "A" and sh["name"] not in ("containment", "core_dolly"):
            continue
        crossed, step_max, who_hit = set(), 0, {}
        hid = n_h = 0
        who = {}
        for f in range(a + 1, b):
            rec = fr[f]
            state = (rec["prof"], tuple(sorted(rec["reveal"].items())), rec.get("gfade", 0) >= 1.0, rec.get("ffade", 0) >= 1.0, rec["fx"].get("world"), rec["fx"].get("kind"), tuple(rec["fx"].get("ghost", ())), tuple(rec["fx"].get("hide", ())))
            if state != last_state:                  # the film modes (cut-away hall, ghosts) change the visible objects: apply them as rendered
                set_frame(rec)
                mirror_viewport()
                for nm in list(bpy.data.objects.keys()):
                    if nm.startswith(FX_PREFIX) or nm.startswith(IGNORE_PREFIX):
                        bpy.data.objects[nm].hide_viewport = True
                last_state = state
                bpy.context.view_layer.update()
            ghosts = {ob.name for ob, _ in ST["film"].swapped}
            dg = bpy.context.evaluated_depsgraph_get()
            c0, c1 = Vector(fr[f - 1]["cam"]), Vector(rec["cam"])
            d = c1 - c0
            if d.length > 1e-6:
                o = c0.copy()
                rem = d.length
                dirn = d.normalized()
                hits = 0
                for _ in range(8):
                    ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, dirn, distance=rem)
                    if not ok:
                        break
                    if not (ob.name.startswith(IGNORE_PREFIX) or any(k in ob.name for k in IGNORE_PARTS)):
                        hits += 1
                        crossed.add(ob.name)
                    step = (loc - o).length + 1e-4
                    o = loc + dirn * 1e-4
                    rem -= step
                    if rem <= 0:
                        break
                step_max = max(step_max, hits)
            # hero visibility
            h = sh.get("hero")
            if h and sh["scale"] != "A":
                ms = [m for m in rec["mols"] if m["id"] == h and not m.get("lap")]
                if ms and ms[0]["vis"] > 0.5:
                    cam = Vector(rec["cam"])
                    pos = Vector(TRACKS[h].pos(ms[0]["sim"]))
                    dirv = pos - cam
                    dist = dirv.length
                    if dist > 1e-4:
                        dirn = dirv.normalized()
                        o = cam.copy()
                        remaining = dist - 1e-3 - 0.01 * dist
                        hit = None
                        for _ in range(6):
                            ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, dirn, distance=remaining)
                            if not ok:
                                break
                            if ob.name in ghosts or ob.name.startswith(IGNORE_PREFIX) or any(k in ob.name for k in IGNORE_PARTS + CONTAINERS):
                                step = (loc - o).length + 1e-4
                                o = loc + dirn * 1e-4
                                remaining -= step
                                if remaining <= 0:
                                    break
                                continue
                            hit = ob.name
                            break
                        n_h += 1
                        if hit:
                            hid += 1
                            who[hit] = who.get(hit, 0) + 1
        out[sh["name"]] = dict(total_cross=len(crossed), max_cross=len(crossed), step_max=step_max, walls=sorted(crossed)[:6],
                               visible_pct=(100.0 * (n_h - hid) / n_h) if n_h else None, who=who)
        print(f"[walls] {sh['name']}: crossed {len(crossed)} {sorted(crossed)[:4]}, hero visible {out[sh['name']]['visible_pct']}", flush=True)
    json.dump(dict(shots=out), open(os.path.join(ROOT, "out", "video", "cam_walls.json"), "w"))




def hero_blocked(sc, dg, cam, pos, ghosts):
    """The hero is hidden by a wall: ray camera to hero. Pipes that hold the molecule (CONTAINERS), ghosted objects and the thin transparent details are not walls."""
    dirv = pos - cam
    dist = dirv.length
    if dist < 1e-4:
        return None
    dirn = dirv.normalized()
    o = cam.copy()
    remaining = dist - 1e-3 - 0.01 * dist
    for _ in range(8):
        ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, dirn, distance=remaining)
        if not ok:
            return None
        if ob.name in ghosts or ob.name.startswith(IGNORE_PREFIX) or any(k in ob.name for k in IGNORE_PARTS + CONTAINERS):
            step = (loc - o).length + 1e-4
            o = loc + dirn * 1e-4
            remaining -= step
            if remaining <= 0:
                return None
            continue
        return ob.name
    return None


# ---------------------------------------------------------------------------
# Film v3 checks (R8: nothing covers the subject of a shot), ray grid over the projection of the subject
# ---------------------------------------------------------------------------
_VESSEL = ("barrel", "fuel", "fuel_nozzles", "guide_tubes", "head", "lower_core_plate", "lower_support", "outlet_insert", "upper_core_plate", "upper_support", "vessel")
SUBJECT_OBJECTS = {"containment": _VESSEL, "core_dolly": _VESSEL, "hp": ("rotor_hp", "stator_vanes_hp"), "condenser": ("v3_cond_water",), "generator": ("generator",)}
FL_H2O_EXT = 2.19
HERO_SUBJECT_SHOTS = ("prim_b1", "prim_b2", "sec_b1", "sec_b2", "sec_b3", "cool_b1", "cool_b2", "fill", "fill2", "condenser")


def ray_dirs(sc, cam_ob, pts_xy):
    """World directions of the camera rays through normalized view coordinates (x, y in 0..1, origin bottom left)."""
    vf = [Vector(v) for v in cam_ob.data.view_frame(scene=sc)]
    # view_frame order: top right, bottom right, bottom left, top left (camera space, looking along -Z)
    tr, br, bl, tl = vf
    mw = cam_ob.matrix_world.to_3x3()
    out = []
    for x, y in pts_xy:
        top = tl.lerp(tr, x)
        bot = bl.lerp(br, x)
        v = bot.lerp(top, y)
        out.append((mw @ v).normalized())
    return out


def subject_occlusion(sc, dg, cam_ob, subject_names, ghosts, n=14):
    """Fraction of the rays through the projection box of the subject that meet another visible object before the subject (R8)."""
    from bpy_extras.object_utils import world_to_camera_view
    obs = [bpy.data.objects[nm] for nm in subject_names if nm in bpy.data.objects and not bpy.data.objects[nm].hide_render]
    if not obs:
        return None, {}
    pts = [ob.matrix_world @ Vector(c) for ob in obs for c in ob.bound_box]
    pr = [world_to_camera_view(sc, cam_ob, p) for p in pts]
    x0, x1 = max(min(p.x for p in pr), 0.0), min(max(p.x for p in pr), 1.0)
    y0, y1 = max(min(p.y for p in pr), 0.0), min(max(p.y for p in pr), 1.0)
    if x1 <= x0 or y1 <= y0:
        return None, {}
    grid = [(x0 + (x1 - x0) * (i + 0.5) / n, y0 + (y1 - y0) * (j + 0.5) / n) for i in range(n) for j in range(n)]
    names = set(subject_names)
    org = cam_ob.matrix_world.translation.copy()
    seen = occl = 0
    who = {}
    for d in ray_dirs(sc, cam_ob, grid):
        o = org.copy()
        for _ in range(10):
            ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, d)
            if not ok:
                break
            if ob.name in ghosts or see_through(ob) or ob.name.startswith(IGNORE_PREFIX + FX_PREFIX) or any(k in ob.name for k in IGNORE_PARTS):
                o = loc + d * 1e-3
                continue
            if ob.name in names:
                seen += 1
            else:
                occl += 1
                who[ob.name] = who.get(ob.name, 0) + 1
            break
    tot = seen + occl
    return (occl / tot if tot else None), who


def see_through(ob):
    """Objects that are mostly faded out (fade >= 0.5, the ground and fill sheets in their dissolve) do not hide anything."""
    return ob.get("fade", 0.0) >= 0.5


def hero_occlusion(sc, dg, cam_ob, hero_pos, R, ghosts, n=16):
    """Fraction of 17 rays (centre and a ring of n) from the camera to the hero disc that meet a visible foreground object first (R8, hero as subject)."""
    org = cam_ob.matrix_world.translation.copy()
    hp = Vector(hero_pos)
    v = (hp - org)
    dist = v.length
    u = v.normalized()
    e1 = u.cross(Vector((0, 0, 1)))
    if e1.length < 1e-6:
        e1 = u.cross(Vector((1, 0, 0)))
    e1.normalize()
    e2 = u.cross(e1)
    r = FL_H2O_EXT * R * 0.9
    targets = [hp] + [hp + (e1 * math.cos(2 * math.pi * k / n) + e2 * math.sin(2 * math.pi * k / n)) * r for k in range(n)]
    blocked, who = 0, {}
    for T in targets:
        d = (T - org)
        L = d.length
        d.normalize()
        o = org.copy()
        for _ in range(10):
            ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, d)
            if not ok or (loc - org).length > L - 0.02 * dist:
                break
            if ob.name in ghosts or see_through(ob) or ob.name.startswith(IGNORE_PREFIX + FX_PREFIX) or any(k in ob.name for k in IGNORE_PARTS):
                o = loc + d * 1e-3
                continue
            blocked += 1
            who[ob.name] = who.get(ob.name, 0) + 1
            break
    return blocked / len(targets), who


def check_subjects(plan):
    """R8 per shot: worst fraction of the subject covered (every 6th frame). Writes out/video/v3_subjects.json."""
    sc = ST["sc"]
    meta, fr = plan["meta"], plan["frames"]
    FFX = ST["film"]
    out = {}
    only = opt("--only")
    for sh in meta["shots"]:
        subj = SUBJECT_OBJECTS.get(sh["name"])
        hero_mode = sh["name"] in HERO_SUBJECT_SHOTS
        if not (subj or hero_mode) or (only and sh["name"] not in only.split(",")):
            continue
        a, b = int(round(sh["t0"] * meta["fps"])), min(int(round(sh["t1"] * meta["fps"])), len(fr) - 1)
        worst, who_all, series, by_frame = 0.0, {}, [], {}
        for f in range(a, b, 6):
            set_frame(fr[f])
            mirror_viewport()
            for nm in list(bpy.data.objects.keys()):
                if nm.startswith(FX_PREFIX) or nm.startswith(IGNORE_PREFIX):
                    bpy.data.objects[nm].hide_viewport = True
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            if hero_mode:
                import flow as FL_
                rec_ = fr[f]
                ms_ = [m for m in rec_["mols"] if m["id"] == sh["hero"] and m["vis"] > 0.5]
                if not ms_:
                    continue
                hp_ = TRACKS[sh["hero"]].pos(ms_[0]["sim"])
                R_ = FL_.ZONE_R[sh["hero"]]["tower_fill"] if rec_["fx"].get("fillfilm") else rec_["fx"].get("R", 0.1)
                frac, who = hero_occlusion(sc, dg, sc.camera, hp_, R_, {ob.name for ob, _ in FFX.swapped})
            else:
                frac, who = subject_occlusion(sc, dg, sc.camera, subj, {ob.name for ob, _ in FFX.swapped})
            if frac is None:
                continue
            series.append(round(frac, 3))
            worst = max(worst, frac)
            if frac > 0.1:
                by_frame[f] = (round(frac, 2), sorted(who))
            for k, v in who.items():
                who_all[k] = who_all.get(k, 0) + v
        out[sh["name"]] = dict(worst=round(worst, 3), series=series, by_frame=by_frame, who=dict(sorted(who_all.items(), key=lambda kv: -kv[1])[:6]))
        log("subject", sh["name"], out[sh["name"]]["worst"], list(out[sh["name"]]["who"])[:4])
    p = os.path.join(ROOT, "out", "video", "v4_subjects.json")
    old = json.load(open(p)) if os.path.exists(p) and only else {}
    old.update(out)
    json.dump(old, open(p, "w"), indent=1)



# ---------------------------------------------------------------------------
# Film v4: clearance of the hero ring and halo (spec section 2). Every vertex of the ring and of the visible halo is tested with a ray from the
# camera; the ones behind a surface of the scene are brought forward along their own camera ray (same image, never cut by geometry).
# ---------------------------------------------------------------------------
def make_probe(sc, ghosts):
    def ignorable(ob):
        return ob.name in ghosts or see_through(ob) or ob.name.startswith(IGNORE_PREFIX + FX_PREFIX) or any(k in ob.name for k in IGNORE_PARTS)

    def probe(cam, V):
        import numpy as np
        dg = bpy.context.evaluated_depsgraph_get()
        org = Vector(cam)
        out = np.full(len(V), np.inf)
        for i, q in enumerate(V):
            d = Vector(q) - org
            L = d.length
            if L < 1e-6:
                continue
            d.normalize()
            o = org.copy()
            for _ in range(12):
                ok, loc, nrm, ix, ob, mat = sc.ray_cast(dg, o, d)
                if not ok or (loc - org).length > L:
                    break
                if ignorable(ob):
                    o = loc + d * 1e-3
                    continue
                out[i] = (loc - org).length
                break
        return out
    return probe


def hero_clear_pass(plan):
    """--hero-clear [--range a b] [--apply]: probe every frame where a hero ring or halo is drawn. Without a table in the plan the result is the lift
    needed (written to out/video/hero_lift.json); with the table applied (plan records carry "hl") it is the residual (worst per shot, written to
    out/video/hero_clear.json)."""
    import numpy as np
    sc = ST["sc"]
    meta, fr = plan["meta"], plan["frames"]
    FFX = ST["film"]
    ghosts = {ob.name for ob, _ in FFX.swapped}
    FX_.Hero.probe = make_probe(sc, ghosts)
    a, b = (int(opt("--range")), int(ARGV[ARGV.index("--range") + 2])) if opt("--range") else (0, meta["n"] - 1)
    table, stats, last_state, t0 = {}, {}, None, time.time()
    tag = opt("--tag", "")

    def probe_rec(rec, key, shot):
        nonlocal last_state
        state = (rec["prof"], tuple(sorted(rec["reveal"].items())), rec.get("gfade", 0) >= 1.0, rec.get("ffade", 0) >= 1.0, round(rec.get("ofade", 0.0), 1))
        set_profile(rec)
        set_fades(rec)
        if state != last_state:
            mirror_viewport()
            bpy.context.view_layer.update()
            last_state = state
        for h in FFX.heroes.values():
            h.need = None
        set_frame(rec)
        got = {}
        worst = 0.0
        for hid, h in FFX.heroes.items():
            if not h.need:
                continue
            w = max([float(np.max(v)) for v in h.need.values()] + [0.0])
            worst = max(worst, w)
            if w > 0.003:
                got[hid] = {k: [round(float(x), 4) for x in (v[:64] if k == "ring" else v)] for k, v in h.need.items() if float(np.max(v)) > 0.003}
        st = stats.setdefault(shot, dict(frames=0, clipped=0, worst=0.0, worst_frame=None))
        st["frames"] += 1
        if got:
            st["clipped"] += 1
            table[key] = got
        if worst > st["worst"]:
            st["worst"], st["worst_frame"] = round(worst, 4), key

    stride = int(opt("--stride", "1"))                  # probe every stride-th frame; the frames in between take the elementwise max of their two probed neighbours
    probed = []
    for f in range(a, min(b, meta["n"] - 1) + 1):
        rec = fr[f]
        if not rec["mols"] or rec["fx"].get("kind") in ("none", "fuelctx", "fuel1d"):
            continue
        if stride > 1 and f % stride and f != min(b, meta["n"] - 1) and fr[f]["shot"] == fr[max(f - 1, 0)]["shot"] and not rec.get("alt"):
            continue
        probed.append(f)
        probe_rec(rec, str(f), rec["shot"])
        if rec.get("alt") and rec.get("xfade", 0.0) > 0.004:
            alt = dict(rec)
            alt.update(rec["alt"])
            alt.pop("alt", None)
            if alt["mols"] and alt["fx"].get("kind") not in ("none", "fuelctx", "fuel1d"):
                probe_rec(alt, f"{f}a", alt["shot"])
        if f % 100 == 0:
            log("hero-clear", f, f"{time.time() - t0:.0f}s", len(table))
    FX_.Hero.probe = None
    if stride > 1:
        def merge(g0, g1):
            out = {}
            for hid in set(g0) | set(g1):
                d0, d1 = g0.get(hid, {}), g1.get(hid, {})
                out[hid] = {}
                for k in set(d0) | set(d1):
                    v0, v1 = d0.get(k), d1.get(k)
                    out[hid][k] = list(v0 if v1 is None else v1 if v0 is None else np.maximum(v0, v1).round(4)) if (v0 is None or v1 is None or len(v0) == len(v1)) else v0
            return {h: v for h, v in out.items() if v}
        for p0, p1 in zip(probed[:-1], probed[1:]):
            if p1 - p0 <= 1 or p1 - p0 > stride or fr[p0]["shot"] != fr[p1]["shot"]:
                continue
            for g in range(p0 + 1, p1):
                m_ = merge(table.get(str(p0), {}), table.get(str(p1), {}))
                if m_:
                    table[str(g)] = m_
    name = "hero_lift" if not any(r.get("hl") for r in fr) else "hero_clear"
    json.dump(dict(table=table, stats=stats), open(os.path.join(ROOT, "out", "video", f"{name}{tag}.json"), "w"))
    log("hero-clear", name, {k: (v["clipped"], v["frames"], v["worst"]) for k, v in stats.items()})

PIPE_SEGMENTS = ("outlet_nozzle", "hot_leg", "main_steam_line", "steam_valves", "crossunder", "crossover", "cw_outlet_box", "cw_return_pipe", "tower_riser",
                 "tower_distribution")
FX_PREFIX = ("stages_", "v2_", "plant_fx", "crowd_", "h2o_", "halo_", "ring_", "trail_", "loop_", "fx_", "molecule", "mol_outline", "pulse")


def check_crowd(plan):
    import numpy as np
    """Automatic checks on the key stills (review package): (1) crowd molecules outside the fluid volume of their segment (must be 0), measured twice:
    against the radius table and by a ray cast from the axis through the molecule (pipes only); (2) the container of the hero (an object within reach of the
    hero) is in the frame and the hero is not hidden. Writes out/video/crowd_check.json."""
    sc = ST["sc"]
    meta, fr = plan["meta"], plan["frames"]
    FFX = ST["film"]
    rows = []
    last_state = None
    shots = meta["shots"]
    for name, t in meta["key_stills"].items():
        f = int(round(t * meta["fps"]))
        rec = fr[f]
        set_frame(rec)
        sh = next((s for s in shots if s["t0"] <= t < s["t1"]), shots[-1])
        mirror_viewport()
        for nm in list(bpy.data.objects.keys()):
            if nm.startswith(FX_PREFIX) or nm.startswith(IGNORE_PREFIX):
                bpy.data.objects[nm].hide_viewport = True
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        cam = Vector(rec["cam"])
        row = dict(still=name, frame=f, t=round(t, 2), shot=sh["name"], crowd=0, out_table=0, out_ray=0, hero_checked=False)
        cr = FFX.crowd.last if rec["fx"].get("kind") == "crowd" else None
        if cr is not None and len(cr["P"]):
            hero = rec["fx"]["hero"]
            tr = TRACKS[hero]
            idx = np.clip(np.searchsorted(tr.s, cr["s"]), 0, len(tr.s) - 1)
            segname = [tr.segments[i]["name"] for i in tr.segidx[idx]]
            d = np.linalg.norm(cr["P"] - cr["C"], axis=1)
            row["crowd"] = int(len(d))
            bad = (cr["rl"] <= 0.0) | (d > 0.8 * cr["rl"] + 1e-6) | (d + cr["mol_r"] > cr["rl"] + 1e-6)
            row["out_table"] = int(bad.sum())
            nray = 0
            for k in range(len(d)):
                if segname[k] not in PIPE_SEGMENTS or d[k] < 1e-6:
                    continue
                dirn = Vector(cr["P"][k] - cr["C"][k]).normalized()
                ok, loc, nrm, ix, ob, mat = sc.ray_cast(dg, Vector(cr["C"][k]), dirn, distance=float(cr["rl"][k]) * 2.0 + 0.5)
                if ok and (loc - Vector(cr["C"][k])).length < d[k] + cr["mol_r"]:
                    nray += 1
                    row.setdefault("ray_fail", []).append([segname[k], round(float(d[k]), 3), round((loc - Vector(cr["C"][k])).length, 3), round(float(cr["rl"][k]), 3), ob.name])
            row["out_ray"] = nray
            # film v4 (spec 3): the crowd axis C is centred in the pipe: rays on both sides along two directions across the flow, offset of C from the middle of
            # the walls as a fraction of the pipe diameter (the band the crowd fills on screen must stay within 15 % of the pipe diameter of the true axis)
            offs = []
            for k in range(0, len(d), 6):
                if segname[k] not in PIPE_SEGMENTS:
                    continue
                tg = Vector(cr["tg"][k]).normalized()
                n1 = tg.cross(Vector((0, 0, 1)) if abs(tg.z) < 0.9 else Vector((1, 0, 0))).normalized()
                for u in (n1, tg.cross(n1).normalized()):
                    hp_ = []
                    for sg_ in (1.0, -1.0):
                        ok, loc, nrm, ix, ob, mat = sc.ray_cast(dg, Vector(cr["C"][k]), u * sg_, distance=float(cr["rl"][k]) * 3.0 + 0.5)
                        hp_.append((loc - Vector(cr["C"][k])).length if ok else None)
                    if hp_[0] is not None and hp_[1] is not None and hp_[0] + hp_[1] > 1e-6:
                        offs.append(abs(hp_[0] - hp_[1]) / (hp_[0] + hp_[1]))
            if offs:
                row["axis_off_max"] = round(float(max(offs)), 3)
                row["axis_off_med"] = round(float(np.median(offs)), 3)
        # hero container
        if sh.get("hero") and sh["scale"] != "A" and rec["fx"].get("kind") not in ("relay", "fuel1d", "cfd", "sub", "fuelctx", "none"):
            ms = [m for m in rec["mols"] if m["id"] == sh["hero"] and not m.get("lap")]
            if ms and ms[0]["vis"] > 0.5:
                hp = Vector(TRACKS[sh["hero"]].pos(ms[0]["sim"]))
                rl = FFX.seg_radius(sh["hero"], ms[0]["sim"])
                fh = FFX.fh(rec)
                dmax = max(2.0 * rl, 0.5 * fh)
                hits = []
                for dv in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    ok, loc, nrm, ix, ob, mat = sc.ray_cast(dg, hp, Vector(dv), distance=dmax)
                    if ok:
                        hits.append((loc, ob.name))
                cv = bpy.data.objects[ST["cam_name"]] if "cam_name" in ST else ST["sc"].camera
                from bpy_extras.object_utils import world_to_camera_view
                inframe = lambda p: (lambda c: 0.0 < c.x < 1.0 and 0.0 < c.y < 1.0 and c.z > 0)(world_to_camera_view(sc, sc.camera, p))
                in_f = [h for h in hits if inframe(h[0])]
                vol = {"cool_b2": "site_plume", "fill": "tower_fill_modules"}.get(sh["name"])     # containers that are volumes or dense arrays: no clean ray hit
                if vol and not in_f:
                    vo = bpy.data.objects.get(vol)
                    if vo is not None and not vo.hide_render:
                        in_f = [(hp, vol)]
                row.update(hero_checked=True, hero_in_frame=bool(inframe(hp)), container_hits=len(hits), container_in_frame=len(in_f),
                           container=sorted({h[1] for h in in_f})[:4], hero_blocked=hero_blocked(sc, dg, cam, hp, {ob.name for ob, _ in FFX.swapped}) or None)
        rows.append(row)
    tot = dict(crowd=sum(r["crowd"] for r in rows), out_table=sum(r["out_table"] for r in rows), out_ray=sum(r["out_ray"] for r in rows),
               hero_frames=sum(1 for r in rows if r["hero_checked"]),
               hero_fail=[r["still"] for r in rows if r["hero_checked"] and not (r["hero_in_frame"] and r["container_in_frame"] > 0 and not r["hero_blocked"])])
    json.dump(dict(rows=rows, total=tot), open(os.path.join(ROOT, "out", "video", "crowd_check.json"), "w"), indent=1)
    log("crowd check", tot)


def crowd_ray_outside(rec, FFX):
    """R2 by geometry (fix round 2): number of crowd molecules of the current frame whose extent leaves the pipe or vessel they travel in. The test of the radius
    table (d <= 0.8 rl) cannot see a table that is wider than the real pipe (the main steam line crowd rode on the pipe at 0.38 m against 0.3175 m): a ray from
    the axis point C through every molecule (pipes) must not hit a wall before the molecule and its extent. Returns (n tested, n outside)."""
    import numpy as np
    cr = FFX.crowd.last if rec["fx"].get("kind") == "crowd" else None
    if rec["fx"].get("pipe") == "sg":
        cr = FFX.crowd_sg.last
    if cr is None or not len(cr["P"]):
        return 0, 0
    sc = ST["sc"]
    hide = [ob for ob in bpy.data.objects if ob.name.startswith(FX_PREFIX) or ob.name.startswith(IGNORE_PREFIX)]
    was = [ob.hide_viewport for ob in hide]
    for ob in hide:
        ob.hide_viewport = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    tr = TRACKS[rec["fx"]["hero"]]
    idx = np.clip(np.searchsorted(tr.s, cr["s"]), 0, len(tr.s) - 1)
    segname = [tr.segments[i]["name"] for i in tr.segidx[idx]]
    d = np.linalg.norm(cr["P"] - cr["C"], axis=1)
    n_t, n_bad = 0, 0
    for k in range(len(d)):
        if segname[k] not in PIPE_SEGMENTS or d[k] < 1e-6:
            continue
        n_t += 1
        dirn = Vector(cr["P"][k] - cr["C"][k]).normalized()
        ok, loc, nrm, ix, ob, mat = sc.ray_cast(dg, Vector(cr["C"][k]), dirn, distance=float(cr["rl"][k]) * 2.0 + 0.5)
        hit_d = (loc - Vector(cr["C"][k])).length if ok else 1e9
        if ok and 0.05 < hit_d < d[k] + cr["mol_r"] and ob.name.startswith(("steam_line", "steam_piping", "outlet_nozzle", "hot_leg", "sg_", "crossover", "crossunder")):
            n_bad += 1
            if "--verbose" in ARGV:
                log("  r2 ray", rec["shot"], segname[k], ob.name, "d", round(float(d[k]), 3), "wall", round(float(hit_d), 3), "mol_r", round(float(cr["mol_r"]), 3), "rl", round(float(cr["rl"][k]), 3))
    for ob, h in zip(hide, was):
        ob.hide_viewport = h
    return n_t, n_bad


def check_v3(plan):
    """R1 and R2 per shot on a few frame pairs (writes out/video/v3_checks.json). Hand-built close-ups are measured on their stored crowd sets."""
    import numpy as np
    import video_checks as VC
    sc = ST["sc"]
    meta, fr = plan["meta"], plan["frames"]
    FFX = ST["film"]
    only = opt("--only")
    res = {}
    for sh in meta["shots"]:
        if only and sh["name"] not in only.split(","):
            continue
        a, b = int(round(sh["t0"] * meta["fps"])), min(int(round(sh["t1"] * meta["fps"])), len(fr) - 1)
        fx0 = fr[a + 1].get("fx") or {}
        kind = fx0.get("kind")
        if kind not in ("crowd", "relay"):
            continue
        fs = sorted({int(v) for v in np.linspace(a + 10, b - 12, 14)})
        r1, r1b, n1, r2n, r2t, ncrowd = [], [], [], 0, 0, 0
        ray_t, ray_b = 0, 0
        for f in fs:
            snaps = []
            for ff in (f, f + 1):
                set_frame(fr[ff])
                snaps.append(snapshot_v3(fr[ff], FFX))
            s0, s1 = snaps
            if kind == "crowd":
                set_frame(fr[f])
                nt_, nb_ = crowd_ray_outside(fr[f], FFX)
                ray_t += nt_
                ray_b += nb_
            for key, d0 in s0.items():
                d1 = s1.get(key)
                if d1 is None or len(d0["idx"]) == 0:
                    continue
                ratio, nn, straight = (None, 0, 1.0) if d0.get("no_r1") else VC.r1_ratio(d0["P"] - d0["jg"], d0["idx"], d1["P"] - d1["jg"], d1["idx"], d0["hero"], d1["hero"], d0["diam"], tangent=d0.get("tan"), tan_c=d0.get("tan_c"))
                if ratio is not None:
                    if "--verbose" in ARGV:
                        vh_ = np.asarray(d1["hero"]) - np.asarray(d0["hero"])
                        com, a_, b_ = np.intersect1d(d0["idx"], d1["idx"], return_indices=True)
                        vv = (d1["P"][b_] - d1["jg"][b_] - d0["P"][a_] + d0["jg"][a_])
                        if "--vdump" in ARGV:
                            sel_ = np.linalg.norm(d0["P"][a_] - d0["hero"], axis=1) < 4.0 * d0["diam"]
                            log("  vh", np.round(vh_ / d0["diam"], 3), "tan", np.round(d0["tan"], 2), "v samples", np.round(vv[sel_][:6] / d0["diam"], 3).tolist(),
                                "tan_c", np.round(d0["tan_c"][a_][sel_][:4], 2).tolist() if d0.get("tan_c") is not None else None)
                        log("  r1", sh["name"], f, key, round(ratio, 3), nn, "hero step/diam", round(float(np.linalg.norm(vh_)) / d0["diam"], 4),
                            "crowd median step/diam", round(float(np.median(np.linalg.norm(vv, axis=1))) / d0["diam"], 4), "p10/p90", np.round(np.percentile(np.linalg.norm(vv, axis=1) / d0["diam"], [10, 90]), 3).tolist(), "n", len(vv), "tan.vh", round(float(vh_ @ d0["tan"]) / max(float(np.linalg.norm(vh_)), 1e-12), 3) if d0.get("tan") is not None else None)
                    if straight < 0.98:
                        r1b.append(ratio)         # the track bends within 4 diameters (swirl, elbow): listed apart
                    else:
                        r1.append(ratio)
                        n1.append(nn)
                ncrowd += len(d0["idx"])
                r2n += d0["out"]
                if d0["out"] and "--verbose" in ARGV:
                    log("  r2 set", sh["name"], f, key, d0["out"], "of", len(d0["idx"]))
        res[sh["name"]] = dict(kind=kind, frames=len(fs), r1_worst=(max(r1) if r1 else None), r1_median=(float(np.median(r1)) if r1 else None), r1_measured=len(r1),
                               r1_n=(int(np.min(n1)) if n1 else 0), r1_bend=len(r1b), r1_bend_worst=(max(r1b) if r1b else None),
                               crowd=int(ncrowd), r2_out=int(r2n), r2_ray=int(ray_b), r2_ray_tested=int(ray_t))
        log("v3 check", sh["name"], res[sh["name"]])
    p = os.path.join(ROOT, "out", "video", "v4_r1.json")
    old = json.load(open(p)) if os.path.exists(p) and only else {}
    old.update(res)
    json.dump(old, open(p, "w"), indent=1)


def snapshot_v3(rec, FFX):
    """Crowd sets of the current frame: name -> dict(P, jg, idx, hero (flow position of the hero of this stream), diam, out (R2 violations))."""
    import numpy as np
    import flow as FL
    import video_checks as VC
    fx = rec["fx"]
    out = {}
    if fx["kind"] == "relay":
        sc_ = FFX.cache.get(("flow", fx["which"]))
        if sc_ is None or not hasattr(sc_, "snap"):
            return out
        lay, snap = sc_.lay, sc_.snap
        ext = FL.H2O_EXT * lay["Rc"]
        for s in snap["sets"]:
            if fx["which"] == 3 and s["name"] == "inside":      # boiling: the hero lives outside the tubes, the water inside the tube is not its stream
                continue
            idx = np.nonzero(s["keep"])[0]
            hero = snap["h_old"] if s["hero"] == "old" else snap["h_new"]
            hero = np.array(hero[1] if isinstance(hero, tuple) and len(hero) == 2 and not np.isscalar(hero[0]) and False else hero, float)
            bad = (VC.count_outside_inside(lay, s["P"], s["keep"], ext) if s["name"] == "inside" else VC.count_outside_outside(lay, sc_.cent, s["P"], s["keep"], ext))
            out[s["name"]] = dict(P=s["P"][idx], jg=s["jg"][idx], idx=idx, hero=hero, diam=2.0 * ext, out=bad)
        return out
    # crowd kinds
    m = next((m for m in rec["mols"] if m["id"] == fx["hero"]), None)
    if m is None:
        return out
    tr = TRACKS[fx["hero"]]
    hp = np.array(tr.pos(m["sim"]))
    tg = np.array(tr.pos(m["sim"] + 0.02)) - np.array(tr.pos(m["sim"] - 0.02))
    tg = tg / max(np.linalg.norm(tg), 1e-12)
    if fx.get("fillfilm") and getattr(FFX, "fill_scene", None) is not None and hasattr(FFX.fill_scene, "last_film"):
        s = FFX.fill_scene.last_film
        R = FL.ZONE_R[fx["hero"]]["tower_fill"]
        hp = hp + FFX.fill_scene.hero_shift(fx, hp, R)
        sy = FFX.fill_scene
        bad = int(np.sum((s["P"][:, 1] < sy.y_lo - 0.05) | (s["P"][:, 1] > sy.y_hi + 0.05) | (s["P"][:, 2] < sy.Z_LO - 0.12) | (s["P"][:, 2] > sy.Z_HI + 0.12)))
        out["film"] = dict(P=s["P"], jg=s["jg"], idx=s["idx"], hero=hp, tan=tg, diam=2.0 * FL.H2O_EXT * R * FL.CROWD_SCALE, out=bad,
                           no_r1=(fx["shot"] == "fill2"))      # fill2: the hero has left the film and rises with the air (arrows), there is no crowd to compare with
    elif fx.get("cond") and getattr(FFX, "cond_scene", None) is not None and hasattr(FFX.cond_scene, "last_steam"):
        s = FFX.cond_scene.last_steam
        hp = FL.cond_lane(hp)
        c = FL.COND
        hw = c["width"] / 2
        P = s["P"]
        bad = int(np.sum((np.abs(P[:, 0] - c["xc"]) > hw) | (P[:, 1] < c["ycut"]) | (P[:, 1] > c["ycut"] + 8.1) | (P[:, 2] < c["bundle_top"]) | (P[:, 2] > c["flange_z"])))
        out["steam"] = dict(P=P, jg=s["jg"], idx=s["idx"], hero=hp, tan=tg, diam=2.0 * FL.H2O_EXT * 0.25 * FL.CROWD_SCALE, out=bad)
    elif FFX.crowd.last is not None and len(FFX.crowd.last["P"]):
        cr = FFX.crowd.last
        idx = np.clip(np.searchsorted(tr.s, cr["s"]), 0, len(tr.s) - 1)
        d = np.linalg.norm(cr["P"] - cr["C"], axis=1)
        bad = int(((cr["rl"] <= 0.0) | (d > 0.8 * cr["rl"] + 1e-6) | (d + cr["mol_r"] > cr["rl"] + 1e-6)).sum())
        if bad and "--verbose" in ARGV:
            ib = np.nonzero((cr["rl"] <= 0.0) | (d > 0.8 * cr["rl"] + 1e-6) | (d + cr["mol_r"] > cr["rl"] + 1e-6))[0]
            log("  r2 bad", fx["shot"], round(float(rec["t"] * 30)), [(round(float(d[i] / max(cr["rl"][i], 1e-9)), 3), round(float(cr["rl"][i]), 3), round(float(cr["s"][i]), 2), round(float(cr["mol_r"]), 4)) for i in ib[:4]])
        out["track"] = dict(P=cr["P"], jg=cr["jig"], idx=cr["idx"], hero=hp, tan=tg, tan_c=cr["tg"], diam=2.0 * cr["mol_r"], out=bad)
    return out


def main():
    build()
    plan = json.load(open(PLAN_PATH))
    if "--poster" in ARGV:
        poster(opt("--poster"))
        return
    if "--exec" in ARGV:      # debug: run a script with this module's globals (scene built, plan loaded): --exec path.py [args after --args]
        g = dict(globals())
        g["plan"] = plan
        exec(compile(open(opt("--exec")).read(), opt("--exec"), "exec"), g)
        return
    if "--v2" in ARGV:        # film v2 test images (blender/plant/v2_tests.py): --v2 name1,name2 | all
        import types
        import v2_tests
        v2_tests.run(types.SimpleNamespace(**globals()), plan, opt("--v2"))
        return
    if "--free" in ARGV:      # free camera stills: --free tx,ty,tz,az,el,dist,lens[;next] --prof P --look L --t T --raw DIR
        free_stills(plan)
        return
    if "--check" in ARGV:
        check_occlusion(plan)
        return
    if "--radius-profile" in ARGV:        # debug: max distance to the shaft axis of an object per x bin: --radius-profile name x0,x1,step
        import numpy as np
        nm, rng_ = opt("--radius-profile").split(" ")
        x0, x1, st = [float(v) for v in rng_.split(",")]
        ob = bpy.data.objects[nm]
        P = np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])
        R_ = np.hypot(P[:, 1], P[:, 2] - 12.5)
        seen = set()
        for xv, rv in sorted(zip(np.round(P[:, 0], 2), np.round(R_, 3))):
            if x0 <= xv <= x1 and rv > 0.1 and (xv, rv) not in seen and len(seen) < 80:
                seen.add((xv, rv))
                print("RADIUS", nm, xv, rv)
        return
    if "--names" in ARGV:        # debug: --names substring: every object whose name contains it, with type and collections
        for ob in bpy.data.objects:
            if opt("--names") in ob.name:
                print("NAME", ob.name, ob.type, [c.name for c in ob.users_collection], ob.hide_render, [m.type for m in ob.modifiers], [m.name if m else None for m in ob.data.materials] if ob.type == "MESH" else "")
        return
    if "--dump-near" in ARGV:        # debug: mesh objects whose bounding box centre is in a box x0,x1,y0,y1,z0,z1
        x0, x1, y0, y1, z0, z1 = [float(v) for v in opt("--dump-near").split(",")]
        for ob in bpy.data.objects:
            if ob.type != "MESH":
                continue
            import numpy as np
            c = np.mean([tuple(ob.matrix_world @ Vector(v)) for v in ob.bound_box], axis=0)
            if x0 <= c[0] <= x1 and y0 <= c[1] <= y1 and z0 <= c[2] <= z1:
                print("NEAR", ob.name, [round(float(v), 1) for v in c], [round(float(v), 1) for v in ob.dimensions], len(ob.data.vertices), [m.name for m in ob.data.materials][:2])
        return
    if "--walls" in ARGV:
        check_walls(plan)
        return
    if "--crowd-check" in ARGV:
        check_crowd(plan)
        return
    if "--pipe-center" in ARGV:          # debug: rays up/down/sideways from the track axis of m2 along the nozzle and the main steam line (distance to the pipe walls)
        sc = ST["sc"]
        set_frame(plan["frames"][2262])
        mirror_viewport()
        for nm in list(bpy.data.objects.keys()):
            if nm.startswith(FX_PREFIX) or nm.startswith(IGNORE_PREFIX):
                bpy.data.objects[nm].hide_viewport = True
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        tr = TRACKS["m2"]
        cr_ = ST["film"].crowd_sg.last
        if cr_ is not None:
            sgm = next(x for x in tr.segments if x["name"] == "main_steam_line")
            sa, sb = tr.s_at(sgm["t_enter_s"]), tr.s_at(sgm["t_exit_s"])
            sel = (cr_["s"] > sa + 2.0) & (cr_["s"] < sb)
            dz_ = (cr_["P"] - cr_["C"])[sel]
            print("CROWDZ", int(sel.sum()), "mean dz", round(float(dz_[:, 2].mean()), 3), "min", round(float(dz_[:, 2].min()), 3), "max", round(float(dz_[:, 2].max()), 3), "C z", round(float(cr_["C"][sel][:, 2].mean()), 3), "mol_r", round(float(cr_["mol_r"]), 3), "rl", round(float(cr_["rl"][sel].mean()), 3))
        for nm in ("sg_steam_outlet", "main_steam_line"):
            sg = next(x for x in tr.segments if x["name"] == nm)
            for fr_ in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
                P = Vector(tr.pos(sg["t_enter_s"] + fr_ * (sg["t_exit_s"] - sg["t_enter_s"])))
                t_ = Vector(tr.pos(min(sg["t_enter_s"] + fr_ * (sg["t_exit_s"] - sg["t_enter_s"]) + 0.01, tr.t_end))) - Vector(tr.pos(sg["t_enter_s"] + fr_ * (sg["t_exit_s"] - sg["t_enter_s"])))
                t_.normalize()
                res = []
                for dv in (Vector((0, 0, 1)), Vector((0, 0, -1)), t_.cross(Vector((0, 0, 1))).normalized(), -t_.cross(Vector((0, 0, 1))).normalized()):
                    ok, loc, nrm, ix, ob, mat = sc.ray_cast(dg, P, dv, distance=3.0)
                    res.append((round((loc - P).length, 3), ob.name) if ok else None)
                print("PIPEC", nm, fr_, [round(x, 2) for x in P], [round(x, 2) for x in t_], res)
        return
    if "--hero-clear" in ARGV:
        hero_clear_pass(plan)
        return
    if "--dump" in ARGV:         # debug: --dump name1,name2: mesh stats and clustered coordinates
        import numpy as np
        for nm in ARGV[ARGV.index("--dump") + 1].split(","):
            ob = bpy.data.objects.get(nm)
            if ob is None or ob.type != "MESH":
                print("DUMP", nm, "missing")
                continue
            V = np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])
            print("DUMP", nm, "verts", len(V), "faces", len(ob.data.polygons), "min", V.min(axis=0).round(3), "max", V.max(axis=0).round(3),
                  "mats", [m.name for m in ob.data.materials if m])
            for k, nmx in enumerate("xyz"):
                u = np.unique(V[:, k].round(2))
                print("DUMP   ", nmx, len(u), u[:24])
        return
    if "--ray" in ARGV:          # debug: --ray F u,v  (normalized view coordinates, v up): names of the first objects hit
        fno = int(opt("--ray"))
        u, v = [float(s) for s in ARGV[ARGV.index("--ray") + 2].split(",")]
        set_frame(plan["frames"][fno])
        sc_ = ST["sc"]
        dg = bpy.context.evaluated_depsgraph_get()
        cam = sc_.camera
        frame = [cam.matrix_world @ c for c in cam.data.view_frame(scene=sc_)]
        # view_frame corners: top right, bottom right, bottom left, top left
        pt = frame[3] + (frame[0] - frame[3]) * u + (frame[2] - frame[3]) * (1 - v)
        org = cam.matrix_world.translation
        d = (pt - org).normalized()
        for _ in range(60):
            hit, loc, nrm, idx, ob, mw = sc_.ray_cast(dg, org, d)
            if not hit:
                break
            if not ob.hide_render:
                print("RAY", ob.name, [round(float(c), 1) for c in loc], [c.name for c in ob.users_collection][:2])
            org = loc + d * 0.01
        return
    if "--probe" in ARGV:        # debug: set frame F as rendered and list the visible mesh objects whose bounding box meets a box: --probe F x0,x1,y0,y1,z0,z1
        import numpy as np
        fno = int(opt("--probe"))
        x0, x1, y0, y1, z0, z1 = [float(v) for v in ARGV[ARGV.index("--probe") + 2].split(",")]
        set_frame(plan["frames"][fno])
        sc_ = ST["sc"]
        print("PROBE camera", [round(v, 1) for v in sc_.camera.matrix_world.translation], sc_.camera.data.lens, sc_.camera.data.clip_start, sc_.camera.data.clip_end, sc_.camera.data.shift_y)
        def coll_hidden(c, lc):
            return lc.children.get(c.name) is not None and (lc.children[c.name].exclude or lc.children[c.name].hide_viewport)
        for ob in bpy.data.objects:
            if ob.type != "MESH" or ob.hide_render:
                continue
            bb = np.array([tuple(ob.matrix_world @ Vector(v)) for v in ob.bound_box])
            lo, hi = bb.min(axis=0), bb.max(axis=0)
            if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1 or hi[2] < z0 or lo[2] > z1:
                continue
            cols = [c.name for c in ob.users_collection]
            chid = [c.name for c in ob.users_collection if c.hide_render]
            from bpy_extras.object_utils import world_to_camera_view
            cc = world_to_camera_view(sc_, sc_.camera, Vector((lo + hi) / 2))
            print("PROBE", ob.name, "view", round(cc.x, 2), round(cc.y, 2), round(cc.z, 1), [round(float(v), 1) for v in lo], [round(float(v), 1) for v in hi], cols[:2], "collection hidden" if chid else "")
        return
    if "--subjects" in ARGV:
        check_subjects(plan)
        return
    if "--v3-checks" in ARGV:
        check_v3(plan)
        return
    if "--optimize" in ARGV:
        optimize(plan, opt("--only"))
        return
    if opt("--frames"):
        frames = [int(x) for x in opt("--frames").split(",")]
    else:
        a, b = (int(opt("--range")), int(ARGV[ARGV.index("--range") + 2])) if opt("--range") else (0, plan["meta"]["n"] - 1)
        frames = list(range(a, b + 1, int(opt("--step", 1))))
    render_frames(plan, frames, opt("--raw", os.path.join(ROOT, "out", "video", "raw")), "--skip-existing" in ARGV)


main()
