"""Shared helpers for the plant modules: nuclear.py, turbine.py, site.py (Blender's Python).

Contract (spec/plant.md):
- every module exposes build(mats) -> dict(paths=..., points=...) and runs standalone for its own stills;
- objects go into the collections named by coll(module, part), part in
  "exterior_kept", "exterior_removable", "interior", "detail", "rotor";
- centerlines are written with write_paths(module, segments, points) to out/paths_<module>.json.
"""
import json
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
BL = os.path.dirname(HERE)
ROOT = os.path.dirname(BL)
for p in (BL, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import lib3d as L3  # noqa: E402
from lib3d import hex_lin, make_temp_color, principled, resample_uniform  # noqa: E402,F401
from pwr.geom import G, P, PL, tower_radius  # noqa: E402,F401

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PLANT = P("plant")
GRADE_Z = PL("site.grade_z")

_STOPS_C = PLANT["temperature_stops_c"]
T_MIN_C, T_MAX_C = _STOPS_C[0][0], _STOPS_C[-1][0]
_temp = make_temp_color([[(t - T_MIN_C) / (T_MAX_C - T_MIN_C), c] for t, c in _STOPS_C])


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


def temp_color_lin(t_c):
    """Temperature in degC -> linear RGB on the whole-plant heat cascade (palette plant.temperature_stops_c)."""
    return _temp((t_c - T_MIN_C) / (T_MAX_C - T_MIN_C))


def coll(module, part):
    """Collection '<module>_<part>' linked to the scene (created on first use)."""
    name = f"{module}_{part}"
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def put(ob, module, part):
    """Move object ob into the collection of (module, part)."""
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    coll(module, part).objects.link(ob)
    return ob


def concrete(name, hexc, scale=0.08, rough=0.82, variation=0.07):
    """Concrete with a subtle large-scale tone variation and fine bump (no flat CG grey)."""
    m = principled(name, hexc, 0.0, rough)
    nt = m.node_tree
    n, ln = nt.nodes, nt.links
    b = n["Principled BSDF"]
    tc = n.new("ShaderNodeTexCoord")
    big = n.new("ShaderNodeTexNoise")
    big.inputs["Scale"].default_value = scale
    big.inputs["Detail"].default_value = 3.0
    ln.new(tc.outputs["Object"], big.inputs["Vector"])
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    base = hex_lin(hexc)
    mix.inputs["A"].default_value = (*[c * (1 - variation) for c in base], 1)
    mix.inputs["B"].default_value = (*[c * (1 + variation) for c in base], 1)
    ln.new(big.outputs["Fac"], mix.inputs["Factor"])
    ln.new(mix.outputs["Result"], b.inputs["Base Color"])
    fine = n.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 40.0
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    ln.new(tc.outputs["Object"], fine.inputs["Vector"])
    ln.new(fine.outputs["Fac"], bump.inputs["Height"])
    ln.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def emission(name, hexc, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    n.remove(n["Principled BSDF"])
    e = n.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*hex_lin(hexc), 1)
    e.inputs["Strength"].default_value = strength
    m.node_tree.links.new(e.outputs[0], n["Material Output"].inputs["Surface"])
    return m


def materials():
    """Shared materials of the plant film. Modules may add their own, never redefine these names."""
    ex, pal = PLANT["exterior"], {k: P(k) for k in ("steel_dark", "steel_clad", "internals", "cut_face")}
    mats = {
        "concrete": concrete("concrete", ex["concrete"]),
        "concrete_tower": concrete("concrete_tower", ex["concrete_tower"], scale=0.03),
        "cladding": principled("cladding", ex["cladding"], 0.6, 0.45),
        "roof": principled("roof", ex["roof"], 0.0, 0.7),
        "steel_structure": principled("steel_structure", ex["steel_structure"], 0.9, 0.5),
        "ground": principled("ground", ex["ground"], 0.0, 0.95),
        "grass": principled("grass", ex["grass"], 0.0, 0.95),
        "road": principled("road", ex["road"], 0.0, 0.9),
        "window_warm": emission("window_warm", ex["window_warm"], 3.0),
        "steel_dark": principled("steel_dark", pal["steel_dark"], 1.0, 0.42),
        "steel_clad": principled("steel_clad", pal["steel_clad"], 0.75, 0.34),
        "internals": principled("internals", pal["internals"], 0.85, 0.34),
        "cut": principled("cut", pal["cut_face"], 0.0, 0.62),
    }
    return mats


def write_paths(module, segments, points=None, step=0.05):
    """Write out/paths_<module>.json: segments {name: [[x, y, z], ...]} in flow order, resampled every `step` m.

    points: named 3D points (connection and handoff points), written as they are.
    """
    seg_out = {}
    for name, pts in segments.items():
        pts = [Vector(p) for p in pts]
        seg_out[name] = [[round(c, 4) for c in p] for p in resample_uniform(pts, step)]
    res = {"frame": "data/geometry.json", "module": module, "step_m": step, "segments": seg_out,
           "points": {k: [round(float(c), 4) for c in v] for k, v in (points or {}).items()}}
    path = os.path.join(ROOT, "out", f"paths_{module}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, separators=(",", ":"))
    print(f"[{module}] wrote {path}: {len(seg_out)} segments")
    return path


def camera(name, loc, target, lens=35.0, clip_end=5000.0):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start, cd.clip_end = 0.01, clip_end
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = Vector(loc)
    L3.look_at(ob, target)
    bpy.context.scene.camera = ob
    return ob


def setup_still(res=(2160, 2700), samples=128, preview=False):
    """Cycles still setup of the primary film (AgX, bloom, studio world). Exterior modules replace the world."""
    sc = bpy.context.scene
    L3.setup_render(sc, {"background": P("background")}, preview, res, samples)
    return sc
