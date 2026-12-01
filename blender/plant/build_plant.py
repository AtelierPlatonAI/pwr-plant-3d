"""Whole plant in one Blender scene (Eevee), for the film. Blender's Python.

Usage as a module (the video builder):
    sys.path.insert(0, "blender/plant"); import build_plant as BP
    R = BP.build_plant("exterior")        # builds everything, returns paths, points, handles
    BP.set_look(dict(exterior=1.0), frame=1)  # keyable looks, reveal, clip, cherenkov, plume drift, molecules: see README.md

Standalone stills (Eevee look check):
    blender -b --factory-startup -P blender/plant/build_plant.py -- --still NAME [--preview] [--samples N]
    NAME in full_street full_aerial full_reveal core_fuel m1_hot_leg handoff1 m2_separator hp_blades_molecule handoff2
    fill_evaporation plume_molecule, or a comma list, or "all"; --cam tx,ty,tz,az,el,dist,lens overrides the camera.
"""
import importlib.util
import json
import math
import os
import sys
import time

os.environ["PWR_NO_MAIN"] = "1"      # site.py, turbine.py and build_loop.py must not run their own main() when imported
os.environ["NUCLEAR_NO_MAIN"] = "1"  # same for nuclear.py

import bpy  # noqa: E402
from mathutils import Euler, Vector  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common as C  # noqa: E402
import lib3d as L3  # noqa: E402
import nuclear as NUC  # noqa: E402
import turbine as TUR  # noqa: E402

# site.py shares its name with the stdlib module "site": load it from its file under another name.
_spec = importlib.util.spec_from_file_location("plant_site", os.path.join(HERE, "site.py"))
SITE = importlib.util.module_from_spec(_spec)
sys.modules["plant_site"] = SITE
_spec.loader.exec_module(SITE)

ROOT = C.ROOT
PAL = C.PLANT
FILM_RES = (2160, 2700)
MODULES = ("nuclear", "turbine", "site")
RIG_NAMES = ("rig_key", "rig_rim_l", "rig_rim_r", "rig_fill", "rig_fill_cam")
CHERENKOV_STRENGTH = 0.32          # volume emission of the core glow (build_loop.make_materials)
SUN_BASE = None                    # sun lamp strength of the exterior look, set at build time
STATE = {}                         # handles filled by build_plant()


def log(*a):
    print(f"[plant {time.time() - STATE.get('t0', time.time()):6.1f}s]", *a, flush=True)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def merge_duplicate_materials():
    """Several modules call common.materials(): remap 'name.001' copies onto 'name' (identical definitions) and drop them."""
    n = 0
    for m in list(bpy.data.materials):
        base, _, ext = m.name.rpartition(".")
        if ext.isdigit() and base in bpy.data.materials and bpy.data.materials[base] is not m:
            m.user_remap(bpy.data.materials[base])
            bpy.data.materials.remove(m)
            n += 1
    return n


def check_collisions():
    """Names that Blender had to suffix (.001) are a sign of two modules defining the same name."""
    dup = {"objects": [o.name for o in bpy.data.objects if o.name[-4:-3] == "." and o.name[-3:].isdigit()],
           "collections": [c.name for c in bpy.data.collections if c.name[-4:-3] == "." and c.name[-3:].isdigit()],
           "meshes": [m.name for m in bpy.data.meshes if m.name[-4:-3] == "." and m.name[-3:].isdigit()][:20]}
    return dup


def _plain(paths):
    return {k: [[float(c) for c in p] for p in v] for k, v in paths.items() if not k.startswith("_")}


def build_plant(look="exterior", write_paths=False, preview=False, samples=None, res=FILM_RES, plume=True):
    """Build the whole plant in the current Blender session. Returns a dict:
    paths, points (merged, plain lists), modules (the raw module results), cam, molecule (Molecule), stats.
    """
    t0 = time.time()
    STATE["t0"] = t0
    NUC.prepare()                          # BEFORE build_scene: the detailed SG secondary side needs its options
    NUC.BL.build_scene()                   # resets the file (factory settings, empty scene) and builds loop 1
    sc = bpy.context.scene
    mats = C.materials()
    om = NUC.own_materials(mats)
    NUC.om_cache["steel"] = mats["steel_structure"]
    res_n = NUC.build(mats, om)
    if write_paths:
        NUC.write_outputs(res_n)
    log("nuclear built")
    res_t = TUR.build(mats)
    log("turbine built")
    site_mats = SITE.site_materials()
    res_s = SITE.build(site_mats) if plume else _site_no_plume(site_mats)
    SITE.check_paths(res_s["paths"], res_s["points"])
    if write_paths:
        C.write_paths("site", res_s["paths"], res_s["points"])
    log("site built")
    n_merged = merge_duplicate_materials()
    paths, points = {}, {}
    for mod, r in (("nuclear", res_n), ("turbine", res_t), ("site", res_s)):
        for k, v in _plain(r["paths"]).items():
            paths[k if k not in paths else f"{mod}_{k}"] = v
        for k, v in r["points"].items():
            points[k if k not in points else f"{mod}_{k}"] = [float(c) for c in v]
    setup_scene(sc, preview=preview, samples=samples, res=res)
    cam = make_film_camera()
    mol = Molecule()
    mol2 = Molecule(tag="_b")
    STATE.update(scene=sc, cam=cam, molecule=mol, molecules=[mol, mol2], modules=dict(nuclear=res_n, turbine=res_t, site=res_s), points=points)
    set_look(dict(exterior=1.0 if look == "exterior" else 0.0))
    stats = dict(build_s=round(time.time() - t0, 1), merged_materials=n_merged, collisions=check_collisions())
    log(f"plant built in {stats['build_s']} s; merged {n_merged} duplicate materials; suffixed names: {stats['collisions']}")
    return dict(paths=paths, points=points, modules=STATE["modules"], cam=cam, molecule=mol, stats=stats)


def _site_no_plume(mats):
    sys.argv.append("--no-plume")
    C.ARGS.append("--no-plume")
    return SITE.build(mats)


# ---------------------------------------------------------------------------
# Eevee, world, rig, compositor
# ---------------------------------------------------------------------------
def setup_scene(sc, preview=False, samples=None, res=FILM_RES):
    """Eevee setup of the film: AgX Medium High Contrast, bloom (compositor), shadows, volumes for the plume, world and rig."""
    sc.render.engine = "BLENDER_EEVEE"
    ev = sc.eevee
    ev.taa_render_samples = samples or (24 if preview else 64)
    ev.taa_samples = 16
    ev.use_shadows = True
    ev.shadow_pool_size = "2048"
    ev.shadow_ray_count = 2
    ev.shadow_step_count = 6
    ev.use_raytracing = True
    ev.ray_tracing_method = "SCREEN"
    ev.ray_tracing_options.resolution_scale = "2"
    ev.ray_tracing_options.use_denoise = True
    ev.use_fast_gi = False
    ev.use_volume_custom_range = True
    ev.volumetric_start = 0.05
    ev.volumetric_end = 3000.0         # the plume reaches 600 m from the tower axis, the street camera is about 500 m away
    ev.volumetric_tile_size = "4"
    ev.volumetric_samples = 96
    ev.volumetric_sample_distribution = 0.8
    ev.use_volumetric_shadows = True
    ev.volumetric_shadow_samples = 16
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 50 if preview else 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "16"
    vs = sc.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = "AgX - Medium High Contrast"
    except Exception as exc:  # noqa: BLE001
        log("view look:", exc)
    vs.exposure = 0.0
    make_world(sc)
    make_rig(sc)
    make_compositor(sc)


def _node(nt, idname, **kw):
    n = nt.nodes.new(idname)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def make_world(sc):
    """One world holding both looks: exterior (blue hour, site.setup_world_exterior) and the studio of the primary film.
    The Value node 'look_mix' (1 exterior, 0 studio) blends what the camera sees and what lights the scene."""
    sun = SITE.setup_world_exterior(sc)
    global SUN_BASE
    SUN_BASE = sun.data.energy
    sun.name = "plant_sun"
    w = sc.world
    w.name = "plant_world"
    nt = w.node_tree
    out = nt.nodes["World Output"]
    ext_shader = out.inputs["Surface"].links[0].from_node
    # studio branch: dark flat background for the camera, soft gradient for the reflections (blender/lib3d.py setup_render)
    bg_cam = _node(nt, "ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (*L3.hex_lin(P_BACKGROUND()), 1)
    bg_cam.inputs["Strength"].default_value = 1.0
    tc = _node(nt, "ShaderNodeTexCoord")
    sep = _node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    mr = _node(nt, "ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -1.0, 1.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    ramp = _node(nt, "ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*L3.hex_lin("#07090D"), 1)
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (*L3.hex_lin("#5A6678"), 1)
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    bg_ref = _node(nt, "ShaderNodeBackground")
    bg_ref.inputs["Strength"].default_value = 0.6
    nt.links.new(ramp.outputs["Color"], bg_ref.inputs["Color"])
    lp = _node(nt, "ShaderNodeLightPath")
    mix_s = _node(nt, "ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_s.inputs[0])
    nt.links.new(bg_ref.outputs[0], mix_s.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix_s.inputs[2])
    look = _node(nt, "ShaderNodeValue")
    look.name = look.label = "look_mix"
    look.outputs[0].default_value = 1.0
    final = _node(nt, "ShaderNodeMixShader")
    nt.links.new(look.outputs[0], final.inputs[0])
    nt.links.new(mix_s.outputs[0], final.inputs[1])
    nt.links.new(ext_shader.outputs[0], final.inputs[2])
    nt.links.new(final.outputs[0], out.inputs["Surface"])
    STATE["world_look"] = look
    STATE["sun"] = sun


def P_BACKGROUND():
    return C.P("background")


def make_rig(sc):
    """Studio rig of the primary film (key softbox, two vertical rim strips, fill, camera side fill). Moved by set_rig()."""
    col = bpy.data.collections.new("plant_rig")
    sc.collection.children.link(col)
    specs = [("rig_key", "AREA", (1.0, 0.93, 0.84)), ("rig_rim_l", "AREA", (0.75, 0.84, 1.0)), ("rig_rim_r", "AREA", (1.0, 0.95, 0.9)),
             ("rig_fill", "AREA", (0.95, 0.96, 1.0)), ("rig_fill_cam", "AREA", (0.9, 0.94, 1.0))]
    for name, kind, rgb in specs:
        ld = bpy.data.lights.new(name, kind)
        ld.shape = "RECTANGLE"
        ld.color = rgb
        ld.energy = 0.0
        ob = bpy.data.objects.new(name, ld)
        col.objects.link(ob)
        ob.visible_camera = False      # the softboxes light the scene and never show in the image
    STATE["rig_collection"] = col


def link_rig_to_interiors(enabled=True):
    """Light linking: the rig lights only the interiors (interior, detail, rotor collections and the loop 1 base objects), so that the
    reveal keeps the blue-hour exterior while the opened buildings are readable. enabled=False lights everything again."""
    if enabled:
        col = bpy.data.collections.get("plant_interior_receivers")
        if col is None:
            col = bpy.data.collections.new("plant_interior_receivers")   # not linked to the scene: only a light linking set
            for ob in bpy.data.objects:
                if ob.type != "MESH":
                    continue
                names = [c.name for c in ob.users_collection]
                if any(n.endswith(("_interior", "_detail", "_rotor")) for n in names) or not any(n.split("_")[0] in MODULES for n in names):
                    col.objects.link(ob)
    for name in RIG_NAMES:
        bpy.data.objects[name].light_linking.receiver_collection = col if enabled else None


def rig_layout(target, cam_az_deg, scale, cam_loc=None):
    """Positions, aims, sizes and base powers of the rig lights (same layout as lib3d.light_rig)."""
    from mathutils import Matrix
    base_az = -112.0
    rot = Matrix.Rotation(math.radians(cam_az_deg - base_az), 3, "Z")
    t0 = Vector((0, 0, 7.7))
    tgt = Vector(target)

    def place(v):
        return tgt + (rot @ (Vector(v) - t0)) * scale

    items = {
        "rig_key": (place((-12, -14, 20)), place((0, 0, 7)), 10 * scale, 4 * scale, 4200.0),
        "rig_rim_l": (place((-13, 7, 9)), place((0, 0, 8)), 1.6 * scale, 15 * scale, 5200.0),
        "rig_rim_r": (place((13, 6, 10)), place((0, 0, 8)), 1.6 * scale, 15 * scale, 5200.0),
        "rig_fill": (place((9, -16, 4)), place((0, 0, 6)), 8 * scale, 5 * scale, 700.0),
    }
    if cam_loc is not None:
        items["rig_fill_cam"] = (Vector(cam_loc) * 0.5 + tgt * 0.5, tgt, 6 * scale, 6 * scale, 450.0)
    return items


def _key(ob, path, frame, index=-1):
    ob.keyframe_insert(path, index=index, frame=frame)


def set_rig(target, cam_az_deg, scale=1.0, gain=1.0, cam_loc=None, frame=None):
    """Place the studio rig around `target` for a camera at azimuth cam_az_deg (deg). Power scales with scale^2 (same irradiance).
    frame=None sets the values now, frame=N also keys location, rotation, size and energy at frame N."""
    layout = rig_layout(target, cam_az_deg, scale, cam_loc)
    if cam_loc is None:
        layout.pop("rig_fill_cam", None)
    for name in RIG_NAMES:
        ob = bpy.data.objects[name]
        if name not in layout:
            ob.data.energy = 0.0
            if frame is not None:
                _key(ob.data, "energy", frame)
            continue
        loc, aim, size, size_y, power = layout[name]
        ob.location = loc
        d = Vector(aim) - loc
        q = d.to_track_quat("-Z", "Y")
        ob.rotation_euler = q.to_euler("XYZ", ob.rotation_euler)
        ob.data.size, ob.data.size_y = size, size_y
        ob.data.energy = power * scale * scale * gain
        if frame is not None:
            _key(ob, "location", frame)
            _key(ob, "rotation_euler", frame)
            _key(ob.data, "size", frame)
            _key(ob.data, "size_y", frame)
            _key(ob.data, "energy", frame)


def set_raytracing(enabled):
    """Screen space ray tracing. Off for close-ups with the molecule: the bright emissive point leaves a smear on the nearby surfaces."""
    bpy.context.scene.eevee.use_raytracing = enabled


def set_lamp_shadows(enabled, cam_loc=None):
    """Shadows of the ~30 warm site lamp spots. False: none (aerials, a pool of light needs no shadow and they fill the shadow buffer),
    True: all, a number: only the lamps within that distance (m) of cam_loc (street view)."""
    for ob in bpy.data.objects:
        if ob.type == "LIGHT" and ob.name.startswith(("site_lamp", "site_street", "avi_")):
            if enabled is True or enabled is False:
                ob.data.use_shadow = enabled
            else:
                ob.data.use_shadow = (ob.location - Vector(cam_loc)).length < enabled


def set_look(params, frame=None):
    """Set (and key at `frame` if given) the look of the scene.

    params keys (all optional):
      exterior   1.0 blue hour world and sun, 0.0 studio (dark background, rig). In between: both blended.
      sun        sun lamp strength (default: base strength x exterior)
      rig        dict(target=(x, y, z), az=deg, scale=m, gain=1.0, cam_loc=None); None switches the rig off
      cherenkov  strength of the core glow (default 0.32); 0 hides the halo (fuel close-up)
      glare      threshold of the bloom
      plume_drift  drift of the plume billows
    """
    ext = params.get("exterior", None)
    if ext is not None:
        STATE["world_look"].outputs[0].default_value = ext
        if frame is not None:
            STATE["world_look"].outputs[0].keyframe_insert("default_value", frame=frame)
    sun = STATE["sun"]
    if "sun" in params or ext is not None:
        sun.data.energy = params.get("sun", SUN_BASE * (ext if ext is not None else 1.0))
        if frame is not None:
            _key(sun.data, "energy", frame)
    if "rig" in params:
        r = params["rig"]
        if r is None:
            for name in RIG_NAMES:
                bpy.data.objects[name].data.energy = 0.0
                if frame is not None:
                    _key(bpy.data.objects[name].data, "energy", frame)
        else:
            set_rig(r["target"], r["az"], r.get("scale", 1.0), r.get("gain", 1.0), r.get("cam_loc"), frame)
    if "cherenkov" in params:
        set_cherenkov(params["cherenkov"], frame)
    if "glare" in params:
        set_glare_threshold(params["glare"], frame)
    if "plume_drift" in params:
        set_plume_drift(params["plume_drift"], frame)


def set_cherenkov(strength, frame=None):
    """Strength of the Cherenkov glow of the core (volume emission). 0.32 is the primary film value."""
    m = bpy.data.materials["cherenkov"]
    for nd in m.node_tree.nodes:
        if nd.bl_idname == "ShaderNodeMath" and nd.operation == "MULTIPLY":
            nd.inputs[1].default_value = strength
            if frame is not None:
                nd.inputs[1].keyframe_insert("default_value", frame=frame)
            return
    raise RuntimeError("cherenkov multiply node not found")


def set_plume_drift(value, frame=None):
    """Drift of the plume billows (the video moves it with time; the plume itself is steady)."""
    nd = bpy.data.materials["site_plume"].node_tree.nodes["plume_drift"]
    nd.outputs[0].default_value = value
    if frame is not None:
        nd.outputs[0].keyframe_insert("default_value", frame=frame)


def make_compositor(sc):
    """Soft bloom in the compositor (scene linear, before the view transform), as in the primary film."""
    ng = bpy.data.node_groups.new("plant_comp", "CompositorNodeTree")
    sc.compositing_node_group = ng
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    gl = ng.nodes.new("CompositorNodeGlare")
    out = ng.nodes.new("NodeGroupOutput")
    for k, v in (("Type", "Bloom"), ("Threshold", 1.2), ("Strength", 0.4), ("Size", 0.55), ("Quality", "High")):
        try:
            gl.inputs[k].default_value = v
        except Exception as exc:  # noqa: BLE001
            log("glare input", k, exc)
    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ng.links.new(gl.outputs["Image"], out.inputs[0])
    sc.render.use_compositing = True
    STATE["glare"] = gl


def set_glare_threshold(thr, frame=None):
    gl = STATE["glare"]
    gl.inputs["Threshold"].default_value = thr
    if frame is not None:
        gl.inputs["Threshold"].keyframe_insert("default_value", frame=frame)


# ---------------------------------------------------------------------------
# Camera and clip range
# ---------------------------------------------------------------------------
def make_film_camera(name="plant_cam"):
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 36.0
    cd.lens = 50.0
    cd.clip_start, cd.clip_end = 0.5, 6000.0
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def clip_for(dist_to_subject, far=6000.0):
    """Clip range (start, end) that avoids z-fighting for a subject at dist_to_subject m: start = 2 % of the distance (min 2 mm)."""
    return max(0.002, 0.02 * dist_to_subject), far


def set_clip(cam, start, end, frame=None):
    """Clip start/end of the camera, keyable per shot. Interpolation is constant (a shot never blends two ranges)."""
    cam.data.clip_start, cam.data.clip_end = start, end
    if frame is not None:
        for p in ("clip_start", "clip_end"):
            cam.data.keyframe_insert(p, frame=frame)
        ad = cam.data.animation_data
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                if fc.data_path in ("clip_start", "clip_end"):
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"


def aim_camera(cam, loc, target, lens=50.0, shift_y=0.0, clip=None, frame=None):
    cam.location = Vector(loc)
    L3.look_at(cam, target)
    cam.data.lens = lens
    cam.data.shift_y = shift_y
    clip = clip or clip_for((Vector(target) - Vector(loc)).length)
    set_clip(cam, clip[0], clip[1], frame)
    if frame is not None:
        _key(cam, "location", frame)
        _key(cam, "rotation_euler", frame)
        _key(cam.data, "lens", frame)


# ---------------------------------------------------------------------------
# Reveal (the removable shells leave)
# ---------------------------------------------------------------------------
def removable_collections():
    return [c for c in bpy.data.collections if c.name.endswith("_exterior_removable")]


def _fade_material(m):
    """Copy of material m whose surface fades by the object custom property 'fade' (0 opaque, 1 gone)."""
    key = m.name + "_fade"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    c = m.copy()
    c.name = key
    nt = c.node_tree
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output), None)
    if out is None or not out.inputs["Surface"].links:
        return c
    src = out.inputs["Surface"].links[0].from_socket
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    att = nt.nodes.new("ShaderNodeAttribute")
    att.attribute_type = "OBJECT"
    att.attribute_name = "fade"
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(att.outputs["Fac"], mix.inputs[0])
    nt.links.new(src, mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    c.surface_render_method = "DITHERED"
    if hasattr(c, "use_transparent_shadow"):
        c.use_transparent_shadow = True
    return c


def prepare_reveal():
    """Give every removable object its own fading materials and a 'fade' property (0). Idempotent. Returns the object list."""
    objs = []
    for col in removable_collections():
        for ob in col.all_objects:
            if ob.type != "MESH":
                continue
            if "fade" not in ob:
                ob["fade"] = 0.0
                ob.data.materials  # noqa: B018
                for i, slot in enumerate(ob.material_slots):
                    if slot.material is not None:
                        slot.material = _fade_material(slot.material)
            objs.append(ob)
    return objs


def reveal(f0, f1, mode="fade", stagger=0.0, slide=(0.0, 0.0, -30.0), only=None, hide_after=True):
    """Key the leaving of every *_exterior_removable object between frames f0 and f1.

    mode "fade": the surface dithers to nothing (custom property 'fade' 0 to 1); mode "slide": it moves by `slide` m.
    stagger: fraction of (f1 - f0) over which the start frames of the objects are spread (by collection order, then by name).
    hide_after: also key hide_render to 1 at f1 (nothing is rendered or lit any more).
    """
    objs = [o for o in prepare_reveal() if (only is None or any(s in o.name for s in only))]
    n = max(1, len(objs) - 1)
    span = (f1 - f0) * (1.0 - stagger)
    for i, ob in enumerate(sorted(objs, key=lambda o: (o.users_collection[0].name, o.name))):
        a = f0 + (f1 - f0) * stagger * i / n
        b = a + span
        if mode == "fade":
            ob["fade"] = 0.0
            ob.keyframe_insert('["fade"]', frame=a)
            ob["fade"] = 1.0
            ob.keyframe_insert('["fade"]', frame=b)
        else:
            home = ob.location.copy()
            ob.location = home
            ob.keyframe_insert("location", frame=a)
            ob.location = home + Vector(slide)
            ob.keyframe_insert("location", frame=b)
        if hide_after:
            ob.hide_render = False
            ob.keyframe_insert("hide_render", frame=b - 1)
            ob.hide_render = True
            ob.keyframe_insert("hide_render", frame=b)
            ob.hide_render = False
        _set_constant_interp(ob, ("hide_render",))
    return len(objs)


def _set_constant_interp(ob, paths):
    ad = ob.animation_data
    if ad is None or ad.action is None:
        return
    for fc in _fcurves(ad.action):
        if fc.data_path in paths:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"


def _fcurves(action):
    if hasattr(action, "fcurves"):
        return action.fcurves
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in strip.channelbags:
                out.extend(bag.fcurves)
    return out


def set_revealed(fraction):
    """Static helper (stills): set the 'fade' of every removable object (0 present, 1 gone); at 1 they are hidden from the render."""
    for ob in prepare_reveal():
        ob["fade"] = fraction
        ob.hide_render = fraction >= 1.0


# ---------------------------------------------------------------------------
# Visibility per shot
# ---------------------------------------------------------------------------
ALL_PARTS = [f"{m}_{p}" for m in MODULES for p in ("exterior_kept", "exterior_removable", "interior", "detail", "rotor")] + ["site_plume"]


def set_visibility(show=None, hide=()):
    """Per-shot visibility of the collections (render only). show=None shows everything but `hide`; else only `show` stays.
    Names may be partial: 'nuclear_' matches the whole module. Loop 1 base objects (no module collection) follow 'loop1'."""
    def match(name, pats):
        return any(p in name for p in pats)

    for c in bpy.data.collections:
        if c.name.startswith("plant_"):   # rig and molecules are never culled
            continue
        if show is not None:
            c.hide_render = not match(c.name, show)
        else:
            c.hide_render = match(c.name, hide)
    loop1 = [o for o in bpy.data.objects if o.type == "MESH" and not any(cl.name[:5] in ("nucle", "turbi", "site_") for cl in o.users_collection)]
    vis = (show is None and not match("loop1", hide)) or (show is not None and match("loop1", show))
    for o in loop1:
        o.hide_render = not vis


# ---------------------------------------------------------------------------
# Molecule
# ---------------------------------------------------------------------------
class Molecule:
    """The molecule: a bright warm white point (palette plant.molecule), and for vapor or a droplet the same point with a thin
    bubble rim. place(pos, radius, phase, frame) sets and keys position, size, rim and heat color."""

    def __init__(self, strength=14.0, tag=""):
        col = bpy.data.collections.new("plant_molecule" + tag)
        bpy.context.scene.collection.children.link(col)
        white = L3.hex_lin(PAL["molecule"])
        self.core = self._sphere("molecule" + tag, 5, col)
        self.rim = self._sphere("molecule_rim" + tag, 5, col)
        m = bpy.data.materials.new("molecule" + tag)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*white, 1.0)
        em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        self.core.data.materials.append(m)
        self.em = em
        rm = bpy.data.materials.new("molecule_rim" + tag)
        rm.use_nodes = True
        nt = rm.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em2 = nt.nodes.new("ShaderNodeEmission")
        em2.inputs["Color"].default_value = (*L3.hex_lin(PAL["bubble_rim"]), 1.0)
        em2.inputs["Strength"].default_value = strength * 0.6
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        nt.links.new(geo.outputs["Normal"], dot.inputs[0])
        nt.links.new(geo.outputs["Incoming"], dot.inputs[1])
        ab = nt.nodes.new("ShaderNodeMath")
        ab.operation = "ABSOLUTE"
        nt.links.new(dot.outputs["Value"], ab.inputs[0])
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(ab.outputs[0], inv.inputs[1])
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 7.0
        nt.links.new(inv.outputs[0], pw.inputs[0])
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(pw.outputs[0], mix.inputs[0])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em2.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        rm.surface_render_method = "BLENDED"   # no dither noise on the rim
        rm.use_backface_culling = False
        self.rim.data.materials.append(rm)
        for ob in (self.core, self.rim):
            ob.visible_shadow = False
        self.white = white

    @staticmethod
    def _sphere(name, subdiv, col):
        import bmesh
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        return ob

    def place(self, pos, radius, phase=0, frame=None, cam_loc=None, lift=True):
        """pos: world position (m); radius: visible radius of the bright point (m); phase 0 liquid, 1 vapor, 2 droplet.
        With cam_loc, the point is drawn slightly closer to the camera at the same screen size, so that a cut face a little in front
        of the path never hides it (the same trick as the primary film)."""
        p = Vector(pos)
        r = radius
        if cam_loc is not None and lift:
            d = (Vector(cam_loc) - p)
            k = min(0.6, 0.12 * d.length)
            scale = (d.length - k) / d.length
            p = p + d.normalized() * k
            r = radius * scale
        self.core.location = p
        self.core.scale = (r, r, r)
        rr = r * (2.6 if phase == 1 else 3.2) if phase in (1, 2) else 0.0
        self.rim.location = p
        self.rim.scale = (max(rr, 1e-6),) * 3
        self.rim.hide_render = rr == 0.0
        if frame is not None:
            for ob in (self.core, self.rim):
                _key(ob, "location", frame)
                _key(ob, "scale", frame)
            self.rim.keyframe_insert("hide_render", frame=frame)
            _set_constant_interp(self.rim, ("hide_render",))

    def hide(self, hidden=True):
        self.core.hide_render = self.rim.hide_render = hidden


def load_molecules():
    with open(os.path.join(ROOT, "out", "molecules.json"), encoding="utf-8") as fh:
        return {m["name"]: m for m in json.load(fh)["molecules"]}


def molecule_at(mols, name, t_s):
    """Position and phase of a molecule at its own time t_s (linear interpolation of the samples)."""
    S = mols[name]["samples"]
    ts = [r[0] for r in S]
    import bisect
    i = min(max(bisect.bisect_right(ts, t_s) - 1, 0), len(S) - 2)
    a, b = S[i], S[i + 1]
    w = 0.0 if b[0] == a[0] else min(max((t_s - a[0]) / (b[0] - a[0]), 0.0), 1.0)
    pos = [a[k] + (b[k] - a[k]) * w for k in (1, 2, 3)]
    return Vector(pos), (b[8] if w > 0 else a[8]), a[4] + (b[4] - a[4]) * w   # phase of the sample being entered


def event_t(mols, name, ev):
    return next(e["t_s"] for e in mols[name]["events"] if e["name"] == ev)


def segment_t(mols, name, seg, frac=0.5):
    s = next(s for s in mols[name]["segments"] if s["name"] == seg)
    return s["t_enter_s"] + frac * (s["t_exit_s"] - s["t_enter_s"])


# ---------------------------------------------------------------------------
# Stills (Eevee look check)
# ---------------------------------------------------------------------------
SHOTS = {}


def define_shots(R):
    """Camera and look of each still. Positions come from the paths and the molecule samples (out/molecules.json)."""
    SHOTS.clear()
    mols = load_molecules()
    nuc, tur, site = (R["modules"][k] for k in ("nuclear", "turbine", "site"))
    T = site["tower"]
    G0 = C.GRADE_Z
    no_interiors = ("nuclear_interior", "nuclear_detail", "turbine_interior", "turbine_detail", "turbine_rotor", "loop1")
    pts = R["points"]
    # exterior views
    SHOTS["full_street"] = dict(cam_loc=(SITE.P_STREET_X, -340.0, G0 + 1.7), target=(SITE.P_STREET_X, 1000.0, G0 + 1.7), lens=23.0, shift_y=0.17,
                                hide=no_interiors, clip=(0.5, 8000.0), lamp_shadows=120.0)
    aer_t = Vector((185.0, 65.0, G0 + 60.0))
    aer_loc = aer_t + SITE.ang(SITE.CAM_AZ) * 600.0 + Vector((0, 0, 200.0))
    SHOTS["full_aerial"] = dict(cam_loc=aer_loc, target=aer_t, lens=30.0, hide=no_interiors, clip=(1.0, 8000.0))
    SHOTS["full_reveal"] = dict(cam_loc=aer_loc, target=aer_t, lens=30.0, revealed=True, exterior=1.0,
                                rig=dict(target=aer_t, scale=60.0, gain=1.6, linked=True), clip=(1.0, 8000.0),
                                settings={"eevee.taa_render_samples": 40})
    # core: the fuel insert and the primary molecule at the fuel_insert event
    fi = Vector(pts["fuel_insert"])
    SHOTS["core_fuel"] = dict(target=fi + Vector((0, 0, 0.004)), az=-55.0, el=14.0, dist=0.17, lens=120.0, exterior=0.0, cherenkov=0.02,
                              show=("nuclear_detail",), rig=dict(scale=0.012, gain=1.0), settings={"eevee.use_raytracing": False},
                              molecules=[("m1", event_t(mols, "m1", "fuel_insert"), 0.0021)])
    SHOTS["m1_hot_leg"] = dict(target=Vector((3.8, 0.0, 2.5)), az=-100.0, el=30.0, dist=22.0, lens=50.0, exterior=0.0,
                               hide=("nuclear_exterior", "nuclear_detail", "nuclear_interior", "turbine", "site"), hide_obj=NUC.OTHER_LOOP_PARTS, rig=dict(scale=1.4, gain=1.6),
                               molecules=[("m1", segment_t(mols, "m1", "hot_leg", 0.5), 0.15)])
    ho = Vector(pts["handoff_1"])
    ell = NUC.ELL
    SHOTS["handoff1"] = dict(target=Vector((ho.x - ell.x * 0.045, ho.y - ell.y * 0.045, ho.z)), az=-135.0, el=6.0, dist=0.34, lens=100.0, exterior=0.0,
                             hide=("nuclear_exterior", "nuclear_interior", "turbine", "site"), hide_obj=NUC.OTHER_LOOP_PARTS, rig=dict(scale=0.012, gain=1.0), settings={"eevee.use_raytracing": False},
                             molecules=[("m2", 0.0, 0.0035)])
    SHOTS["m2_separator"] = dict(target=Vector((11.0, 0.0, 16.6)), az=-135.0, el=9.0, dist=17.5, lens=50.0, exterior=0.0,
                                 hide=("nuclear_exterior", "turbine", "site"), hide_obj=NUC.OTHER_LOOP_PARTS, rig=dict(scale=0.6, gain=1.8),
                                 molecules=[("m2", segment_t(mols, "m2", "sg_separators", 0.5), 0.12)])
    lay = tur["lay"]
    hp = Vector(R["paths"]["hp_turbine"][len(R["paths"]["hp_turbine"]) // 2])
    phi_n = TUR.cut_params()
    n_dir = Vector((0.0, math.cos(phi_n), math.sin(phi_n)))
    SHOTS["hp_blades_molecule"] = dict(cam_loc=hp + n_dir * 2.0 + Vector((1.7, -1.2, 0.0)), target=hp + Vector((-0.15, 0, 0)), lens=50.0, exterior=0.0,
                                       revealed=True, hide=("nuclear", "site", "loop1"), rig=dict(scale=0.35, gain=1.0),
                                       molecules=[("m2", segment_t(mols, "m2", "hp_turbine", 0.5), 0.02)])
    det = tur["det"]
    h2 = Vector((det["x_h"] - 0.012, det["y_h"], det["z_h"] + 0.012))
    d2 = Vector((0.55, -0.62, 0.55)).normalized() * 0.36
    SHOTS["handoff2"] = dict(target=h2, cam_loc=h2 + d2, lens=80.0, exterior=0.0, revealed=True, show=("turbine_detail",),
                             rig=dict(scale=0.018, gain=1.0, round=True), settings={"eevee.use_raytracing": False},
                             molecules=[("m2", segment_t(mols, "m2", "condenser_shell", 0.995), 0.0025), ("m3", 0.0, 0.0022)])
    tz = T.z_e
    fl_t = T.W(0.0, 0.0, tz)
    SHOTS["fill_evaporation"] = dict(target=fl_t, cam_loc=T.W(0.40, -0.30, tz + 0.07), lens=85.0, exterior=0.0, clip=(0.02, 50.0),
                                     hide=("nuclear", "turbine", "loop1", "plume", "removable"), rig=dict(scale=0.035, gain=1.8, round=True), settings={"eevee.taa_render_samples": 40, "eevee.use_raytracing": False},
                                     molecules=[("m3", event_t(mols, "m3", "evaporation") + 0.01, 0.004)])
    c = T.c
    pl_t = Vector((c.x + 90.0, c.y + 60.0, G0 + 235.0))
    pl_loc = c + SITE.ang(SITE.CAM_AZ + 25.0) * 560.0 + Vector((0, 0, G0 + 120.0))
    SHOTS["plume_molecule"] = dict(target=pl_t, cam_loc=pl_loc, lens=30.0, hide=no_interiors, clip=(1.0, 8000.0),
                                   molecules=[("m3", event_t(mols, "m3", "plume_droplet") + 25.0, 5.0)])


def render_still(name, cfg_override=None, preview=False, out_dir=None):
    cfg = dict(SHOTS[name])
    if cfg_override:
        cfg.update(cfg_override)
    sc = bpy.context.scene
    cam = STATE["cam"]
    mols = load_molecules()
    # reset: nothing of the previous still leaks
    set_visibility(None, ())
    set_revealed(1.0 if cfg.get("revealed") else 0.0)
    set_look(dict(exterior=cfg.get("exterior", 1.0), rig=None, cherenkov=cfg.get("cherenkov", CHERENKOV_STRENGTH),
                  glare=cfg.get("glare", 1.2), plume_drift=cfg.get("plume_drift", 0.0), sun=cfg.get("sun", None)
                  if cfg.get("sun") is not None else SUN_BASE * cfg.get("exterior", 1.0)))
    for ob in STATE.pop("hidden_objs", []):
        ob.hide_render = False
    if cfg.get("show") is not None or cfg.get("hide"):
        set_visibility(cfg.get("show"), cfg.get("hide", ()))
    if cfg.get("hide_obj"):
        STATE["hidden_objs"] = [o for o in bpy.data.objects if o.name.startswith(tuple(cfg["hide_obj"]))]
        for ob in STATE["hidden_objs"]:
            ob.hide_render = True
    tgt = Vector(cfg["target"])
    if "cam_loc" in cfg:
        loc = Vector(cfg["cam_loc"])
    else:
        a, e = math.radians(cfg["az"]), math.radians(cfg["el"])
        loc = tgt + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * cfg["dist"]
    aim_camera(cam, loc, tgt, cfg.get("lens", 50.0), cfg.get("shift_y", 0.0), cfg.get("clip"))
    set_lamp_shadows(cfg.get("lamp_shadows", False), loc)
    if cfg.get("rig"):
        r = dict(cfg["rig"])
        d = loc - Vector(r.get("target", tgt))
        set_look(dict(rig=dict(target=r.get("target", tgt), az=math.degrees(math.atan2(d.y, d.x)), scale=r["scale"], gain=r.get("gain", 1.0), cam_loc=loc)))
        link_rig_to_interiors(bool(r.get("linked")))
        if r.get("round"):
            for n in ("rig_key", "rig_fill", "rig_fill_cam"):
                ld = bpy.data.objects[n].data
                ld.shape = "DISK"
                ld.size = max(ld.size, ld.size_y)
    for mol in STATE["molecules"]:
        mol.hide(True)
    for mol, (mname, t_s, radius) in zip(STATE["molecules"], cfg.get("molecules", [])):
        pos, phase, _ = molecule_at(mols, mname, t_s)
        mol.hide(False)
        mol.place(pos, radius, phase, cam_loc=loc)
    saved = []
    for key, val in cfg.get("settings", {}).items():   # scene settings of this still only (restored after the render)
        obj = sc
        parts = key.split(".")
        for p_ in parts[:-1]:
            obj = getattr(obj, p_)
        saved.append((obj, parts[-1], getattr(obj, parts[-1])))
        setattr(obj, parts[-1], val)
    path = os.path.join(out_dir or os.path.join(ROOT, "out", "stills"), f"plant_{name}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc.render.filepath = path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    for obj, attr, old in saved:
        setattr(obj, attr, old)
    log(f"still {name}: {dt:.1f} s -> {path}")
    return path, dt


def main():
    names = C.arg("--still", "full_street")
    preview = "--preview" in C.ARGS
    samples = C.arg("--samples")
    R = build_plant("exterior", preview=preview, samples=int(samples) if samples else None, write_paths="--write-paths" in C.ARGS)
    if "--no-render" in C.ARGS:
        return
    define_shots(R)
    todo = list(SHOTS) if names == "all" else names.split(",")
    override = None
    if C.arg("--cam"):
        v = [float(x) for x in C.arg("--cam").split(",")]
        override = dict(target=tuple(v[:3]), az=v[3], el=v[4], dist=v[5], lens=v[6])
    times = {}
    first = {}
    for n in todo:
        _, dt = render_still(n, override, preview, C.arg("--out-dir"))
        first[n] = round(dt, 1)
        if "--twice" in C.ARGS:   # second pass: steady frame time without shader compilation (what the animation pays per frame)
            _, dt = render_still(n, override, preview, C.arg("--out-dir"))
        times[n] = round(dt, 1)
    print("[plant] still times (s):", times, "first render incl. shader compile:", first, "build:", R["stats"]["build_s"])


if __name__ == "__main__" or "--still" in C.ARGS or "--no-render" in C.ARGS:
    if not os.environ.get("PLANT_NO_MAIN"):
        main()
