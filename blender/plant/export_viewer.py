"""Export the plant to a Draco glb for the 3D web viewer (contract: spec/viewer.md). Blender's Python, headless.

    blender -b --factory-startup -P blender/plant/export_viewer.py

Writes docs/viewer/plant.glb and docs/viewer/scene_report.json (VIEWER_LITE=1: plant-lite.glb and scene_report-lite.json for phones).
Steps: build the plant (exterior look, preview), classify every object (equipment eq_<id>, shell group shell_<group>,
context ctx_<name>, or dropped), bake modifiers, decimate heavy meshes to the triangle budget, rebuild every material as
plain Principled PBR, group under top-level empties carrying the extras, export with Draco.
"""
import json
import math
import os
import re
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import build_plant as BP  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
# VIEWER_LITE=1: phone version (plant-lite.glb), a much smaller triangle budget so mobile GPUs do not lose the context
LITE = os.environ.get("VIEWER_LITE") == "1"
SUFFIX = "-lite" if LITE else ""
OUT_GLB = os.path.join(ROOT, "docs", "viewer", f"plant{SUFFIX}.glb")
OUT_REPORT = os.path.join(ROOT, "docs", "viewer", f"scene_report{SUFFIX}.json")

MAX_BYTES = (4 if LITE else 15) * 1024 * 1024
TRI_BUDGET = 500_000 if LITE else 1_500_000
TRI_TARGET = 330_000 if LITE else 1_380_000  # decimation target, leaves room for the splits Draco does not remove
BIG_MESH = 3_000 if LITE else 15_000  # meshes above this are decimation candidates (contract: about 30 k; the budget needs more)
MIN_RATIO = 0.02 if LITE else 0.06
PROTECTED_MIN = 0.12 if LITE else 0.4  # blades and rotors keep at least this ratio
GLASS_ALPHA = 0.3
EMISSIVE_CAP = 6.0          # glTF emissive strength cap (film lamps go up to 60)

# ---------------------------------------------------------------------------
# Classification: Blender object name -> eq id / shell group / ctx name / drop
# ---------------------------------------------------------------------------
CIRCUIT = {
    "reactor_vessel": "primary", "steam_generators": "primary", "reactor_coolant_pumps": "primary",
    "pressurizer": "primary", "primary_piping": "primary",
    "main_steam_lines": "secondary", "hp_turbine": "secondary", "moisture_separator_reheaters": "secondary",
    "lp_turbines": "secondary", "generator": "secondary", "condenser": "secondary", "feedwater": "secondary",
    "circulating_water": "cooling", "pumphouse": "cooling", "cooling_tower": "cooling",
    "containment": "site", "turbine_hall": "site", "auxiliary_buildings": "site", "switchyard": "site",
}
EQ_ORDER = list(CIRCUIT)
SHELL_EQ = {"containment": "containment", "auxiliary": "auxiliary_buildings", "turbine_hall": "turbine_hall",
            "tower": "cooling_tower", "pumphouse": "pumphouse", "ground": "circulating_water"}
SHELL_ORDER = list(SHELL_EQ)
CTX_ORDER = ["ground", "apron", "roads", "fence", "guardhouse", "lamps", "trees", "cars", "tracks", "aviation_lights"]

# exact names (Blender names, before sanitizing) and prefix rules; first match wins
EXACT = {}


def _add(kind, key, names):
    for n in names:
        EXACT[n] = (kind, key)


_add("eq", "reactor_vessel", ["vessel", "head", "barrel", "crdm_nuts", "divider_plate", "fuel", "fuel_nozzles", "guide_tubes",
                              "lower_core_plate", "lower_support", "upper_core_plate", "upper_support", "outlet_insert",
                              "wrapper_low", "wrapper_top"])
_add("eq", "steam_generators", ["sg_head", "sg_shell", "tubesheet", "u_tubes", "sg_dryer", "sg_feedring", "sg_jtubes",
                                "sg_restrictor", "sg_riser_chamber", "sg_sep_deck", "sg_separators", "sg_tube_support_plates",
                                "sg_water_level", "sg_wrapper", "sg_loop2", "sg_loop3", "sg_loop4"])
_add("eq", "reactor_coolant_pumps", ["pump_casing", "pump_motor", "pump_neck", "pump_stand", "impeller", "pump_loop2",
                                     "pump_loop3", "pump_loop4"])
_add("eq", "pressurizer", ["pressurizer", "surge_line"])
_add("eq", "primary_piping", ["hot_leg", "cold_leg", "crossover_leg", "pipes_loop2", "pipes_loop3", "pipes_loop4",
                              "supports_loop1", "supports_loop2", "supports_loop3", "supports_loop4"])
# lines_kept: steam and feedwater runs of loops 2 to 4 outside the containment (one mesh, mostly main steam)
_add("eq", "main_steam_lines", ["steam_line_loop1", "steam_piping", "msiv_actuator", "lines_kept"])
_add("eq", "feedwater", ["feed_line_loop1", "feedwater_equipment", "feedwater_piping", "heater_shells", "heater_tubes_hp",
                         "heater_tubes_lp"])
_add("eq", "hp_turbine", ["hp_casing", "stator_vanes_hp", "rotor_hp"])
_add("eq", "moisture_separator_reheaters", ["msr_chevron_plates", "msr_nozzles", "msr_reheater_tubes", "msr_shells", "msr_supports"])
_add("eq", "lp_turbines", ["lp_outer_casing", "lp_inner_casing", "stator_vanes_lp_a", "stator_vanes_lp_b", "stator_vanes_lp_c",
                           "rotor_lp_a", "rotor_lp_b", "rotor_lp_c"])
_add("eq", "generator", ["generator_stator_frame", "generator_terminal_box", "exciter_stator_frame", "rotor_generator", "rotor_exciter"])
_add("eq", "condenser", ["condenser_hotwell_water", "condenser_plates", "condenser_shells", "condenser_tubes", "condenser_waterboxes"])
_add("eq", "circulating_water", ["cw_pipes", "cw_buried_pipes", "cw_trench"])
_add("eq", "pumphouse", ["pumphouse_walls", "pumphouse_interior"])
_add("eq", "cooling_tower", ["tower_shell_kept", "tower_columns_kept", "tower_basin_concrete", "tower_basin_water",
                             "tower_fill_modules", "tower_fill_insert_neighbors", "tower_risers", "tower_mains_laterals",
                             "tower_nozzles", "tower_eliminators", "tower_supports"])
_add("eq", "containment", ["cont_shell_kept", "cont_liner_kept", "basemat", "buttress_140", "buttress_20", "dome_mast", "deck",
                           "compartment_walls"])
_add("eq", "turbine_hall", ["wall_north", "wall_west", "wall_east", "hall_exterior_equipment", "hall_floor", "hall_frame",
                            "operating_deck", "deck_columns_rails", "bridge_crane", "turbine_pedestal", "bearing_housings"])
_add("eq", "auxiliary_buildings", ["auxiliary_kept", "control_kept", "fuel_kept", "diesel_kept"])
_add("eq", "switchyard", ["site_switchyard", "site_switchyard_buildings", "site_gantries", "site_transformers", "site_bushings",
                          "site_firewalls", "site_pylons", "site_lines"])
_add("shell", "containment", ["cont_shell_sector", "cont_liner_sector", "buttress_-100", "equipment_hatch", "personnel_airlock",
                              "lines_sector"])
_add("shell", "auxiliary", ["auxiliary_removable"])
_add("shell", "tower", ["tower_shell_removable", "tower_columns_removable", "tower_eliminators_cut"])
_add("shell", "pumphouse", ["pumphouse_removable"])
_add("shell", "ground", ["cw_ground_strip", "site_apron_removable", "site_roads_removable", "site_road_marks_removable"])
_add("ctx", "ground", ["ground_far", "ground_platform"])
_add("ctx", "apron", ["site_apron", "tower_apron"])
_add("ctx", "roads", ["site_roads", "site_road_marks"])
_add("ctx", "fence", ["site_fence", "site_fence_mesh"])
_add("ctx", "guardhouse", ["site_guardhouse"])
_add("ctx", "lamps", ["site_floodlights", "site_lamp_heads", "site_lamp_poles", "site_street_heads", "site_street_poles"])
_add("ctx", "trees", ["site_trees", "site_trunks"])
_add("ctx", "cars", ["site_cars"])
_add("ctx", "tracks", ["site_tracks"])
_add("ctx", "aviation_lights", ["tower_aviation_lights"])

DROP_EXACT = {
    "cherenkov": "film only: volume emission of the core glow, no surface to export",
    "site_distant_hills": "film only: distant hills",
    "tower_rain": "film only: rain streaks",
    "tower_foam": "film only: foam",
    "tower_spray_cones": "film only: spray cones",
    "site_plume": "film only: plume volume",
}
DROP_BY_COLLECTION = {
    "nuclear_detail": "film only: nuclear_detail", "site_detail": "film only: site_detail",
    "turbine_detail": "film only: turbine_detail", "plant_molecule": "film only: molecule",
    "plant_molecule_b": "film only: molecule", "plant_rig": "film only: light rig", "site_plume": "film only: plume volume",
}
LOOSE_RULES = [  # (regex, kind, key)
    (r"^msiv_part_", "eq", "main_steam_lines"),
    (r"^lp_(inner|outer)_casing(\.\d+)?$", "eq", "lp_turbines"),
    (r"^roof_\d+$", "shell", "turbine_hall"),
    (r"^wall_south_\d+$", "shell", "turbine_hall"),
]


def classify(ob):
    """Returns (kind, key, reason): kind in eq, shell, ctx, drop."""
    if ob.type != "MESH":
        return "drop", None, f"film only: {ob.type.lower()} object"
    for c in ob.users_collection:
        if c.name in DROP_BY_COLLECTION:
            return "drop", None, DROP_BY_COLLECTION[c.name]
    if ob.name in DROP_EXACT:
        return "drop", None, DROP_EXACT[ob.name]
    if ob.name in EXACT:
        return EXACT[ob.name][0], EXACT[ob.name][1], ""
    for rx, kind, key in LOOSE_RULES:
        if re.match(rx, ob.name):
            return kind, key, ""
    return "drop", None, "unmapped (no equipment, shell or context rule)"


def safe(name):
    """glTF node name: no ':' '.' '/' '[' ']' (three.js strips them)."""
    return re.sub(r"[:./\[\]]", "_", name)


def log(*a):
    print("[export]", *a, flush=True)


# ---------------------------------------------------------------------------
# Materials: plain Principled PBR
# ---------------------------------------------------------------------------
def _lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


class Evaluator:
    """Mean value of a socket: procedural textures give their mean (0.5), ramps and mixes are evaluated on it."""

    def __init__(self):
        self.depth = 0

    def socket(self, s):
        """Returns a list of floats (1 or 4 values)."""
        if not s.is_linked:
            dv = getattr(s, "default_value", 0.5)
            try:
                return [float(x) for x in dv]
            except TypeError:
                return [float(dv)]
        link = s.links[0]
        self.depth += 1
        try:
            if self.depth > 24:
                return [0.5]
            return self.node(link.from_node, link.from_socket)
        finally:
            self.depth -= 1

    def scalar(self, s):
        v = self.socket(s)
        return sum(v[:3]) / 3.0 if len(v) >= 3 else v[0]

    def color(self, s):
        v = self.socket(s)
        if len(v) == 1:
            return [v[0], v[0], v[0], 1.0]
        if len(v) == 3:
            return [v[0], v[1], v[2], 1.0]
        return v[:4]

    def node(self, n, out):
        t = n.bl_idname
        if t in ("ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexMusgrave", "ShaderNodeTexWave"):
            return [0.5, 0.5, 0.5, 1.0] if out.name in ("Color",) else [0.5]
        if t == "ShaderNodeValToRGB":
            fac = min(1.0, max(0.0, self.scalar(n.inputs["Fac"])))
            return list(n.color_ramp.evaluate(fac))
        if t in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            fac = min(1.0, max(0.0, self.scalar(n.inputs[0])))
            a = self.color(n.inputs[6] if t == "ShaderNodeMix" else n.inputs[1])
            b = self.color(n.inputs[7] if t == "ShaderNodeMix" else n.inputs[2])
            mode = n.blend_type
            if mode == "MULTIPLY":
                r = [a[i] * (1 - fac + fac * b[i]) for i in range(3)]
            elif mode == "ADD":
                r = [a[i] + fac * b[i] for i in range(3)]
            else:
                r = [a[i] * (1 - fac) + b[i] * fac for i in range(3)]
            return r + [1.0]
        if t == "ShaderNodeMapRange":
            v = self.scalar(n.inputs["Value"])
            f0, f1 = self.scalar(n.inputs["From Min"]), self.scalar(n.inputs["From Max"])
            t0, t1 = self.scalar(n.inputs["To Min"]), self.scalar(n.inputs["To Max"])
            k = (v - f0) / (f1 - f0) if f1 != f0 else 0.0
            if n.clamp:
                k = min(1.0, max(0.0, k))
            return [t0 + (t1 - t0) * k]
        if t == "ShaderNodeMath":
            a = self.scalar(n.inputs[0])
            b = self.scalar(n.inputs[1])
            op = n.operation
            f = {"ADD": a + b, "SUBTRACT": a - b, "MULTIPLY": a * b, "DIVIDE": a / b if b else 0.0,
                 "MINIMUM": min(a, b), "MAXIMUM": max(a, b), "POWER": abs(a) ** b if a else 0.0,
                 "ABSOLUTE": abs(a), "SINE": math.sin(a), "FRACT": a - math.floor(a),
                 "LESS_THAN": 1.0 if a < b else 0.0}.get(op, a)
            return [min(1.0, max(0.0, f)) if n.use_clamp else f]
        if t == "ShaderNodeCombineXYZ":
            return [self.scalar(i) for i in n.inputs] + [1.0]
        if t == "ShaderNodeCombineColor":
            return [self.scalar(i) for i in list(n.inputs)[:3]] + [1.0]
        if t in ("ShaderNodeSeparateColor", "ShaderNodeSeparateXYZ"):
            return self.color(n.inputs[0])[:3]
        if t == "ShaderNodeRGB":
            return list(n.outputs[0].default_value)
        if t == "ShaderNodeValue":
            return [n.outputs[0].default_value]
        return [0.5]


def surface_params(m):
    """Plain PBR parameters of material m, from the shader feeding the active Material Output."""
    p = dict(color=[0.5, 0.5, 0.5], metallic=0.0, roughness=0.5, alpha=1.0, emissive=[0, 0, 0], strength=0.0, glass=False)
    nt = m.node_tree if m.use_nodes else None
    if nt is None:
        c = list(m.diffuse_color)
        p.update(color=c[:3], metallic=m.metallic, roughness=m.roughness)
        return p
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output), None)
    if out is None or not out.inputs["Surface"].links:
        return p
    ev = Evaluator()
    shaders = []   # (weight, node)

    def walk(sock, w):
        if not sock.is_linked:
            return
        n = sock.links[0].from_node
        if n.bl_idname == "ShaderNodeMixShader":
            f = min(1.0, max(0.0, ev.scalar(n.inputs[0])))
            walk(n.inputs[1], w * (1 - f))
            walk(n.inputs[2], w * f)
        elif n.bl_idname == "ShaderNodeAddShader":
            walk(n.inputs[0], w)
            walk(n.inputs[1], w)
        else:
            shaders.append((w, n))

    walk(out.inputs["Surface"], 1.0)
    if not shaders:
        return p
    shaders.sort(key=lambda x: -x[0])
    # a mix of a Principled and an emission keeps the Principled surface; a pure emission becomes an emissive material
    principled = [s for s in shaders if s[1].bl_idname == "ShaderNodeBsdfPrincipled"]
    if principled:
        n = principled[0][1]
        c = ev.color(n.inputs["Base Color"])
        p["color"] = c[:3]
        p["metallic"] = ev.scalar(n.inputs["Metallic"])
        p["roughness"] = ev.scalar(n.inputs["Roughness"])
        p["alpha"] = min(1.0, max(0.0, ev.scalar(n.inputs["Alpha"])))
        tw = ev.scalar(n.inputs["Transmission Weight"])
        es = ev.scalar(n.inputs["Emission Strength"])
        if es > 0:
            p["emissive"] = ev.color(n.inputs["Emission Color"])[:3]
            p["strength"] = es
        p["glass"] = tw > 0.5 or p["alpha"] < 0.95
    else:
        n = shaders[0][1]
        if n.bl_idname == "ShaderNodeEmission":
            col = ev.color(n.inputs["Color"])[:3]
            p.update(color=[0, 0, 0], roughness=0.5, emissive=col, strength=ev.scalar(n.inputs["Strength"]))
        elif n.bl_idname in ("ShaderNodeBsdfDiffuse", "ShaderNodeBsdfGlossy", "ShaderNodeBsdfAnisotropic"):
            p["color"] = ev.color(n.inputs["Color"])[:3]
            p["metallic"] = 1.0 if n.bl_idname != "ShaderNodeBsdfDiffuse" else 0.0
            p["roughness"] = ev.scalar(n.inputs["Roughness"]) if "Roughness" in n.inputs else 0.5
    if re.search(r"glass|skylight|water_level", m.name) or m.name == "nuc_water":
        p["glass"] = True
    return p


def make_plain(m, p):
    """Replace the node tree of m by Output + Principled with the plain parameters p."""
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pb = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(pb.outputs["BSDF"], out.inputs["Surface"])
    pb.inputs["Base Color"].default_value = (*p["color"], 1.0)
    pb.inputs["Metallic"].default_value = min(1.0, max(0.0, p["metallic"]))
    pb.inputs["Roughness"].default_value = min(1.0, max(0.0, p["roughness"]))
    pb.inputs["Transmission Weight"].default_value = 0.0
    alpha = 1.0
    if p["glass"]:
        alpha = min(0.4, max(0.25, p["alpha"] if p["alpha"] < 0.95 else GLASS_ALPHA))
    pb.inputs["Alpha"].default_value = alpha
    if p["strength"] > 0 and max(p["emissive"]) > 0:
        pb.inputs["Emission Color"].default_value = (*[min(1.0, max(0.0, x)) for x in p["emissive"]], 1.0)
        pb.inputs["Emission Strength"].default_value = min(EMISSIVE_CAP, p["strength"])
    else:
        pb.inputs["Emission Strength"].default_value = 0.0
        pb.inputs["Emission Color"].default_value = (0, 0, 0, 1)
    m.surface_render_method = "BLENDED" if alpha < 1.0 else "DITHERED"
    if hasattr(m, "blend_method"):
        try:
            m.blend_method = "BLEND" if alpha < 1.0 else "OPAQUE"
        except Exception:  # noqa: BLE001
            pass
    return alpha


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def tri_count(me):
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def bake_modifiers(ob):
    """Replace the mesh by its evaluated mesh (modifiers, geometry nodes) and drop the modifiers."""
    for mod in [m for m in ob.modifiers if m.type == "BEVEL"]:   # bevels double the triangle count, invisible at viewer distance
        ob.modifiers.remove(mod)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=False, depsgraph=dg)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = safe(ob.name)
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return me


def decimate(ob, ratio):
    mod = ob.modifiers.new("dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=False, depsgraph=dg)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = old.name
    bpy.data.meshes.remove(old)
    return me


def plan_ratios(counts, protected):
    """Per-object keep ratio so the total fits TRI_TARGET. Meshes under BIG_MESH stay. Protected (blades, rotors) lose less."""
    big = {k: c for k, c in counts.items() if c > BIG_MESH and k not in KEEP_AS_IS}
    small = sum(counts.values()) - sum(big.values())
    floor = BIG_MESH * 0.6

    def ratio(r, k, c):
        rk = min(1.0, max(PROTECTED_MIN, r * 2.5)) if k in protected else r * WEIGHT.get(k, 1.0)
        return min(1.0, max(rk, floor / c))

    def total(r):
        return small + sum(c * ratio(r, k, c) for k, c in big.items())

    if small + sum(big.values()) <= TRI_TARGET or not big:
        return {}
    lo, hi = MIN_RATIO, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if total(mid) > TRI_TARGET:
            hi = mid
        else:
            lo = mid
    return {k: ratio(lo, k, c) for k, c in big.items()}


# decimation weights: hero shapes keep more triangles, things hidden inside others or made of regular tubes keep fewer
WEIGHT = {"vessel": 2.5, "head": 2.5, "sg_head": 2.5, "sg_shell": 2.5, "pump_casing": 2.0, "pump_motor": 2.0, "hp_casing": 2.0,
          "cont_shell_kept": 2.5, "cont_liner_kept": 2.0, "tower_shell_kept": 2.0, "tower_shell_removable": 2.0,
          "hot_leg": 1.5, "crossover_leg": 1.5, "cold_leg": 1.5, "pump_loop2": 1.5, "pump_loop3": 1.5, "pump_loop4": 1.5,
          "sg_loop2": 1.5, "sg_loop3": 1.5, "sg_loop4": 1.5,
          "u_tubes": 0.35, "tower_fill_modules": 0.5, "tower_nozzles": 0.5, "tower_risers": 0.7, "tower_eliminators": 0.6,
          "sg_dryer": 0.6, "sg_separators": 0.6, "site_trees": 0.7, "feed_line_loop1": 0.7, "steam_line_loop1": 0.7,
          "steam_piping": 0.7, "feedwater_piping": 0.7, "lines_kept": 0.7}
if LITE:  # the tower rim and the dome are the first things seen: keep them smooth on phones too
    WEIGHT.update({"tower_shell_kept": 6.0, "tower_shell_removable": 6.0, "cont_shell_kept": 4.0})
# flat ground patches: collapse decimation tilts them out of the plane (scattered triangles), they stay as built
KEEP_AS_IS = {"site_apron", "site_apron_removable", "site_roads", "site_road_marks", "ground_platform", "cw_ground_strip",
              "tower_apron"}
# Ground stack: the film layers its overlays a few mm apart, which z-fights in a web viewer (camera hundreds of m away).
# Lift each layer by a clear step above the ground (platform top at z = -4.0): apron +0.05 (tower apron too), hall floor +0.03, tracks and switchyard gravel +0.10,
# roads +0.15, road marks +0.20 (m). Values are the shift to apply to the film mesh (its top sits at the given z).
GROUND_LIFT = {"site_apron": (-3.98, 0.05), "site_apron_removable": (-3.98, 0.05), "site_tracks": (-3.978, 0.10),
               "site_switchyard": (-3.96, 0.10), "site_roads": (-3.96, 0.15), "site_roads_removable": (-3.956, 0.15),
               "site_road_marks": (-3.934, 0.20), "site_road_marks_removable": (-3.935, 0.20),
               "tower_apron": (-3.96, 0.05), "hall_floor": (-4.0, 0.03)}
GROUND_Z = -4.0
PROTECTED_PREFIX = ("rotor_", "stator_vanes_", "msr_chevron")


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    R = BP.build_plant("exterior", preview=True)
    sc = bpy.context.scene
    sc.frame_set(1)
    log(f"scene built in {time.time() - t0:.0f} s, {len(bpy.data.objects)} objects")

    # make every object visible to the exporter, whatever the exterior look hid
    def unhide(lc):
        lc.exclude = False
        lc.hide_viewport = False
        for ch in lc.children:
            unhide(ch)
    unhide(bpy.context.view_layer.layer_collection)
    for c in bpy.data.collections:
        c.hide_viewport = False
        c.hide_render = False
    for ob in bpy.data.objects:
        ob.hide_viewport = False
        ob.hide_render = False
        ob.hide_set(False)

    # 1. classify, drop
    dropped, keep = [], []
    for ob in list(bpy.data.objects):
        kind, key, reason = classify(ob)
        if kind == "drop":
            dropped.append({"object": ob.name, "reason": reason})
        else:
            keep.append((ob, kind, key))
    for d in dropped:
        o = bpy.data.objects.get(d["object"])
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)

    # 2. bake modifiers, drop empty meshes
    counts_before, counts = {}, {}
    final = []
    for ob, kind, key in keep:
        if ob.parent is not None:
            ob.parent = None
        bake_modifiers(ob)
        n = tri_count(ob.data)
        if n == 0:
            dropped.append({"object": ob.name, "reason": "empty mesh (no triangle)"})
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        counts_before[ob.name] = n
        final.append((ob, kind, key))
    log("kept", len(final), "objects,", sum(counts_before.values()), "triangles after modifiers; dropped", len(dropped))

    # 3. decimate
    protected = {k for k in counts_before if k.startswith(PROTECTED_PREFIX)}
    ratios = plan_ratios(counts_before, protected)
    decimated = []
    for ob, kind, key in final:
        r = ratios.get(ob.name)
        if r is not None and r < 0.999:
            before = counts_before[ob.name]
            me = decimate(ob, r)
            after = tri_count(me)
            decimated.append({"object": safe(ob.name), "before": before, "after": after})
            log(f"  decimate {ob.name}: {before} -> {after} (ratio {r:.2f})")
        counts[ob.name] = tri_count(ob.data)

    # 3b. ground stack lifts
    for ob, kind, key in final:
        if ob.name in GROUND_LIFT:
            top, step = GROUND_LIFT[ob.name]
            ob.location.z += GROUND_Z + step - top
    bpy.context.view_layer.update()

    # 4. materials
    mats_used = {s.material for ob, _, _ in final for s in ob.material_slots if s.material}
    mat_report = {}
    for m in sorted(mats_used, key=lambda x: x.name):
        p = surface_params(m)
        alpha = make_plain(m, p)
        mat_report[m.name] = dict(color=[round(x, 3) for x in p["color"]], metallic=round(p["metallic"], 2),
                                  roughness=round(p["roughness"], 2), alpha=round(alpha, 2),
                                  emissive=round(p["strength"], 2))
    for m in list(bpy.data.materials):
        if m not in mats_used:
            bpy.data.materials.remove(m)
    log("materials:", len(mats_used))

    # 5. group under top-level empties with the extras
    for ob in bpy.data.objects:
        for k in list(ob.keys()):
            del ob[k]
        ob.animation_data_clear()
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)
    scene_coll = sc.collection
    groups = {}

    def group(kind, key):
        name = {"eq": f"eq_{key}", "shell": f"shell_{key}", "ctx": f"ctx_{key}"}[kind]
        if name not in groups:
            e = bpy.data.objects.new(name, None)
            e.empty_display_type = "PLAIN_AXES"
            scene_coll.objects.link(e)
            if kind == "eq":
                e["eq"], e["circuit"] = key, CIRCUIT[key]
            elif kind == "shell":
                e["shell"], e["eq"] = key, SHELL_EQ[key]
            else:
                e["ctx"] = key
            groups[name] = dict(empty=e, objects=[], tris=0)
        return groups[name]

    used_names = set()
    for ob, kind, key in final:
        g = group(kind, key)
        if ob.name not in bpy.data.objects:
            continue
        if ob.name not in [o.name for o in scene_coll.objects]:
            scene_coll.objects.link(ob)
        nm = safe(ob.name)
        while nm in used_names or nm in groups:
            nm += "_x"
        used_names.add(nm)
        ob.name = nm
        ob.parent = g["empty"]
        g["objects"].append(nm)
        g["tris"] += tri_count(ob.data)
    total_tris = sum(g["tris"] for g in groups.values())

    # missing groups (contract): every id, shell group and the context nodes must exist
    for k in EQ_ORDER:
        if f"eq_{k}" not in groups:
            log("WARNING empty equipment", k)
    for k in SHELL_ORDER:
        if f"shell_{k}" not in groups:
            log("WARNING empty shell group", k)

    # 6. export
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB, export_format="GLB", export_yup=True, export_apply=False, export_extras=True,
        export_cameras=False, export_lights=False, export_animations=False, export_skins=False, export_morph=False,
        export_texcoords=False, export_normals=True, export_tangents=False, export_materials="EXPORT",
        export_vertex_color="NONE", export_attributes=False, export_image_format="NONE", export_gn_mesh=False,
        use_selection=False, use_visible=False, use_renderable=False,
        export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=7,
        export_draco_position_quantization=20, export_draco_normal_quantization=10, export_draco_generic_quantization=12)
    size = os.path.getsize(OUT_GLB)
    log(f"glb {size / 1e6:.2f} MB, {total_tris} triangles")

    # 7. report
    order = {f"eq_{k}": i for i, k in enumerate(EQ_ORDER)}
    order.update({f"shell_{k}": 100 + i for i, k in enumerate(SHELL_ORDER)})
    order.update({f"ctx_{k}": 200 + i for i, k in enumerate(CTX_ORDER)})
    nodes = []
    for name in sorted(groups, key=lambda n: order.get(n, 999)):
        g = groups[name]
        extras = {k: g["empty"][k] for k in g["empty"].keys()}
        nodes.append(dict(name=name, extras=extras, triangles=g["tris"], objects=sorted(g["objects"])))
    report = dict(glb_bytes=size, triangles=total_tris, nodes=nodes, dropped=sorted(dropped, key=lambda d: d["object"]),
                  decimated=decimated, materials=mat_report)
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=1)
    log("report written; total", f"{time.time() - t0:.0f} s")
    if size > MAX_BYTES or total_tris > TRI_BUDGET:
        log("BUDGET EXCEEDED", size, total_tris)
        sys.exit(2)


main()
