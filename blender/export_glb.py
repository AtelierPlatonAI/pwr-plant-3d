"""Export the primary loop scene of blender/build_loop.py to docs/scene.glb (Draco) for the web page.

Run:
  ~/opt/blender-5.2.5-linux-x64/blender -b --factory-startup -P blender/export_glb.py -- [--out docs/scene.glb] [--meta out/web/scene_meta.json]

build_loop.py is executed without running its `main()` (it renders and writes out/loop_paths.json, we want neither),
then `build_scene()` is called with `--no-streams` (the page draws its own streamlines).
Materials are rebuilt as plain Principled BSDF with the same colors (the glTF exporter maps them one to one).
The glTF exporter converts z-up to y-up: three.js (x, y, z) = Blender (x, z, -y).
"""
import json
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


OUT_GLB = os.path.abspath(arg("--out", os.path.join(ROOT, "docs", "scene.glb")))
OUT_META = os.path.abspath(arg("--meta", os.path.join(ROOT, "out", "web", "scene_meta.json")))
MAX_BYTES = 25 * 1024 * 1024

# Run build_loop.py as a module without its final main() call. It reads its own options from sys.argv.
BL_PATH = os.path.join(HERE, "build_loop.py")
sys.argv = [sys.argv[0], "--", "--no-streams", "--no-render"]
os.environ["PWR_NO_MAIN"] = "1"  # build_loop.py skips its final main() when this is set
with open(BL_PATH, encoding="utf-8") as fh:
    _src = fh.read()
if "PWR_NO_MAIN" not in _src:  # older build_loop.py: drop the trailing main() call by hand
    _src = _src.rstrip()
    assert _src.endswith("main()"), "build_loop.py no longer ends with main()"
    _src = _src[: -len("main()")]
BL = {"__file__": BL_PATH, "__name__": "build_loop"}
exec(compile(_src, BL_PATH, "exec"), BL)

# Web look: plain principled materials. Metallic is reduced a bit (the page has a small studio environment, not a Blender world).
WEB_METALLIC = 0.7


def plain_material(name, color, metallic, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def simplify_materials():
    """Replace every material by a plain principled one (zirc: procedural bands, bundle: specular trick, cherenkov: volume)."""
    pal = BL["PAL"]
    lin = BL["hex_lin"]
    keep_color = {"zirc": pal["zircaloy"], "cherenkov": pal["cherenkov"]}
    mapping = {}
    for mat in list(bpy.data.materials):
        bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.use_nodes else None
        if bsdf is not None and mat.name not in keep_color:
            color = tuple(bsdf.inputs["Base Color"].default_value)
            metallic = float(bsdf.inputs["Metallic"].default_value) * WEB_METALLIC
            rough = float(bsdf.inputs["Roughness"].default_value)
        else:
            color = (*lin(keep_color.get(mat.name, "#808080")), 1.0)
            metallic = 0.6 if mat.name == "zirc" else 0.0
            rough = 0.45 if mat.name == "zirc" else 1.0
        old = mat.name
        mat.name = old + "__src"
        mapping[mat] = plain_material(old, color, metallic, rough)
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for slot in ob.material_slots:
            if slot.material in mapping:
                slot.material = mapping[slot.material]


def to_three(v):
    return [round(v[0], 3), round(v[2], 3), round(-v[1], 3)]


def bounds():
    lo = [1e9] * 3
    hi = [-1e9] * 3
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.name == "cherenkov":
            continue
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            for i in range(3):
                lo[i] = min(lo[i], w[i])
                hi[i] = max(hi[i], w[i])
    return lo, hi


def main():
    sc = BL["build_scene"]()[0]
    sc.frame_set(sc.frame_current)
    simplify_materials()
    lo, hi = bounds()
    bpy.ops.object.select_all(action="DESELECT")
    meshes = [ob for ob in bpy.data.objects if ob.type == "MESH"]
    for ob in meshes:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB, export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
        export_cameras=False, export_lights=False, export_animations=False, export_current_frame=True,
        export_materials="EXPORT", export_texcoords=False, export_normals=True, export_extras=False,
        export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=7,
        export_draco_position_quantization=14, export_draco_normal_quantization=9,
        export_draco_texcoord_quantization=10, export_draco_color_quantization=8, export_draco_generic_quantization=8)
    size = os.path.getsize(OUT_GLB)
    print(f"[export_glb] {OUT_GLB} {size / 1e6:.2f} MB ({len(meshes)} meshes)")
    if size > MAX_BYTES:
        print("[export_glb] WARNING: over the 25 MB target", file=sys.stderr)

    G = BL["G"]
    meta = {
        "bounds": {"min": [round(lo[0], 3), round(lo[2], 3), round(-hi[1], 3)], "max": [round(hi[0], 3), round(hi[2], 3), round(-lo[1], 3)]},
        "core": {"z0": BL["CORE_Z0"], "z1": BL["CORE_Z1"], "pitch": 0.52, "band": 0.085, "first": BL["CORE_Z0"] + 0.05,
                 "radius": BL["CORE_R"]},
        "vessel": {"inner_radius": G("vessel.inner_radius")},
        # overview camera of the stills (Blender frame, degrees), used as the page home view
        "overview": {k: BL["STILLS"]["overview"][k] for k in ("target", "az", "el", "dist")},
    }
    os.makedirs(os.path.dirname(OUT_META), exist_ok=True)
    with open(OUT_META, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[export_glb] {OUT_META}")


main()
