"""Color test still: simplified PWR vessel cutaway with fake streamlines.

Run:
  blender -b --factory-startup -P test_couleurs.py -- --out renders/raw.png [--preview]

Geometry is a plausible Westinghouse 4-loop vessel (approximate dimensions).
Streamlines are hand-made paths (no CFD yet): only the colors are being tested.
"""
import json
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in ARGS
OUT = os.path.abspath(ARGS[ARGS.index("--out") + 1]) if "--out" in ARGS else "/tmp/raw.png"

# ---------------------------------------------------------------------------
# Geometry constants (meters), z = 0 at the outer bottom of the vessel
# ---------------------------------------------------------------------------
R_IN, R_OUT = 2.20, 2.42
Z_BOT_C = 2.42            # centre of the bottom head sphere
Z_FLANGE = 11.2
Z_HEAD_C = 11.75          # centre of the closure head sphere
NOZZLE_Z = 9.6
A_IN, A_OUT = -135.0, -45.0   # nozzle azimuths (deg), both lie on the cut planes
WEDGE = (-135.0, -45.0)       # removed quadrant
CAM_AZ = -112.0               # camera azimuth (deg)
CORE_Z0, CORE_Z1 = 1.95, 5.72
CORE_R = 1.74
Z_AXIS = Vector((0, 0, 1))

# ---------------------------------------------------------------------------
# Palette (sRGB hex) and helpers
# ---------------------------------------------------------------------------
PAL = {
    "bg": "#0A0E14",
    "steel_dark": "#3A4048",
    "steel_clad": "#7A828C",
    "internals": "#6B727C",
    "zirc": "#4A4F57",
    "grid": "#8F96A0",
    "cut": "#A9B0BA",
    "cherenkov": "#5B6BFF",
}
TEMP_STOPS = [(0.0, "#1E6FD9"), (0.38, "#19C3C3"), (0.55, "#F1E7C9"), (0.74, "#F2B134"), (1.0, "#FF6A2B")]


def s2l(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def l2s(c):
    c = min(max(c, 0.0), 1.0)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def hex_srgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def hex_lin(h):
    return tuple(s2l(c) for c in hex_srgb(h))


def lin_to_oklab(c):
    r, g, b = c
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def oklab_to_lin(lab):
    L, a, b = lab
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return tuple(max(0.0, v) for v in (
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))


def to_lch(lab):
    return lab[0], math.hypot(lab[1], lab[2]), math.atan2(lab[2], lab[1])


def from_lch(L, C, h):
    return L, C * math.cos(h), C * math.sin(h)


def temp_color_lin(t):
    """Temperature 0..1 -> linear RGB, interpolated in OKLCH between stops."""
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(TEMP_STOPS, TEMP_STOPS[1:]):
        if t <= t1:
            w = (t - t0) / (t1 - t0)
            L0, C0, h0 = to_lch(lin_to_oklab(hex_lin(c0)))
            L1, C1, h1 = to_lch(lin_to_oklab(hex_lin(c1)))
            dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
            return oklab_to_lin(from_lch(L0 + (L1 - L0) * w, C0 + (C1 - C0) * w, h0 + dh * w))
    return hex_lin(TEMP_STOPS[-1][1])


def smoothstep(a, b, x):
    if b == a:
        return 1.0 if x >= b else 0.0
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def cyl(r, phi_deg, z):
    p = math.radians(phi_deg)
    return Vector((r * math.cos(p), r * math.sin(p), z))


def radial(a_deg):
    a = math.radians(a_deg)
    return Vector((math.cos(a), math.sin(a), 0))


def tangential(a_deg):
    a = math.radians(a_deg)
    return Vector((-math.sin(a), math.cos(a), 0))


def angle_deg(x, y):
    return math.degrees(math.atan2(y, x))


def in_wedge(x, y, margin=0.0):
    if math.hypot(x, y) < 1e-6:
        return False
    a = angle_deg(x, y)
    return WEDGE[0] - margin <= a <= WEDGE[1] + margin


# ---------------------------------------------------------------------------
# Mesh builders
# ---------------------------------------------------------------------------
def arc(cz, rad, a0, a1, n):
    pts = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        r = rad * math.cos(a)
        pts.append((0.0 if abs(r) < 1e-9 else r, cz + rad * math.sin(a)))
    return pts


def revolve_bm(bm, prof, seg=256, origin=Vector((0, 0, 0)), ax=Z_AXIS,
               e1=Vector((1, 0, 0)), e2=Vector((0, 1, 0))):
    """Revolve a closed (r, z) profile; points with r = 0 become poles."""
    rings = []
    for r, z in prof:
        if r < 1e-6:
            rings.append([bm.verts.new(origin + ax * z)])
        else:
            ring = []
            for k in range(seg):
                t = 2 * math.pi * k / seg
                ring.append(bm.verts.new(origin + ax * z + e1 * (r * math.cos(t)) + e2 * (r * math.sin(t))))
            rings.append(ring)
    n = len(rings)
    faces = []
    for i in range(n):
        A, B = rings[i], rings[(i + 1) % n]
        if len(A) == 1 and len(B) == 1:
            continue
        for k in range(seg):
            k2 = (k + 1) % seg
            if len(A) == 1:
                faces.append(bm.faces.new((A[0], B[k2], B[k])))
            elif len(B) == 1:
                faces.append(bm.faces.new((A[k], A[k2], B[0])))
            else:
                faces.append(bm.faces.new((A[k], A[k2], B[k2], B[k])))
    return faces


def obj_from_bm(name, bm):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def revolve(name, prof, seg=256, **frame):
    bm = bmesh.new()
    revolve_bm(bm, prof, seg, **frame)
    return obj_from_bm(name, bm)


def nozzle_frame(a_deg, z):
    ax = radial(a_deg)
    e1 = Z_AXIS.copy()
    e2 = ax.cross(e1)
    return dict(origin=Vector((0, 0, z)), ax=ax, e1=e1, e2=e2)


def wedge_cutter():
    bm = bmesh.new()
    ring2d = [(0.0, 0.0)] + [(16 * math.cos(math.radians(a)), 16 * math.sin(math.radians(a)))
                            for a in [WEDGE[0] + (WEDGE[1] - WEDGE[0]) * i / 6 for i in range(7)]]
    bot = [bm.verts.new((x, y, -3)) for x, y in ring2d]
    top = [bm.verts.new((x, y, 22)) for x, y in ring2d]
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    n = len(ring2d)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    return obj_from_bm("cutter_wedge", bm)


def apply_bool(ob, cutters):
    for c in cutters:
        m = ob.modifiers.new("bool", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.object = c
        m.solver = "EXACT"
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        ob.modifiers.clear()
        old = ob.data
        ob.data = me
        bpy.data.meshes.remove(old)


def on_cut_plane(c, n):
    for a in WEDGE:
        u, nrm = radial(a), tangential(a)
        if abs(c.dot(nrm)) < 4e-3 and c.dot(u) > -1e-3 and abs(n.dot(nrm)) > 0.98:
            return True
    return False


def finish_mesh(ob, mats, inner_test=None, bevel=0.012, sharp_deg=35):
    """mats = [outer, cut, inner?]; assigns per-face material, smooth shading, bevel."""
    me = ob.data
    me.materials.clear()
    for m in mats:
        me.materials.append(m)
    idx = []
    for p in me.polygons:
        c, n = p.center, p.normal
        if on_cut_plane(c, n):
            idx.append(1)
        elif inner_test is not None and inner_test(c):
            idx.append(2)
        else:
            idx.append(0)
    me.polygons.foreach_set("material_index", idx)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    try:
        me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    except Exception as exc:  # noqa: BLE001
        print("[test] sharp edges skipped:", exc)
    if bevel > 0:
        b = ob.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.limit_method = "ANGLE"
        b.angle_limit = math.radians(sharp_deg)
        b.use_clamp_overlap = True


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def principled(name, hexc, metallic=0.0, rough=0.5, spec_tint=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*hex_lin(hexc), 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


def fuel_material():
    """Zircaloy assemblies with lighter spacer-grid bands every 0.52 m."""
    m = principled("zirc", PAL["zirc"], 0.85, 0.38)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs[0])
    sub = N.new("ShaderNodeMath"); sub.operation = "SUBTRACT"; sub.inputs[1].default_value = 2.12
    L.new(sep.outputs["Z"], sub.inputs[0])
    div = N.new("ShaderNodeMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = 0.52
    L.new(sub.outputs[0], div.inputs[0])
    fr = N.new("ShaderNodeMath"); fr.operation = "FRACT"
    L.new(div.outputs[0], fr.inputs[0])
    lt = N.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.085
    L.new(fr.outputs[0], lt.inputs[0])
    lo = N.new("ShaderNodeMath"); lo.operation = "GREATER_THAN"; lo.inputs[1].default_value = 2.0
    L.new(sep.outputs["Z"], lo.inputs[0])
    hi = N.new("ShaderNodeMath"); hi.operation = "LESS_THAN"; hi.inputs[1].default_value = 5.6
    L.new(sep.outputs["Z"], hi.inputs[0])
    m1 = N.new("ShaderNodeMath"); m1.operation = "MULTIPLY"
    L.new(lt.outputs[0], m1.inputs[0]); L.new(lo.outputs[0], m1.inputs[1])
    m2 = N.new("ShaderNodeMath"); m2.operation = "MULTIPLY"
    L.new(m1.outputs[0], m2.inputs[0]); L.new(hi.outputs[0], m2.inputs[1])
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*hex_lin(PAL["zirc"]), 1)
    mix.inputs["B"].default_value = (*hex_lin(PAL["grid"]), 1)
    L.new(m2.outputs[0], mix.inputs["Factor"])
    L.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return m


def stream_material():
    m = bpy.data.materials.new("stream")
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    col = N.new("ShaderNodeAttribute"); col.attribute_name = "temp_col"
    fade = N.new("ShaderNodeAttribute"); fade.attribute_name = "fade"
    glow = N.new("ShaderNodeAttribute"); glow.attribute_name = "glow"
    em = N.new("ShaderNodeEmission")
    L.new(col.outputs["Color"], em.inputs["Color"])
    L.new(glow.outputs["Fac"], em.inputs["Strength"])
    tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader")
    L.new(fade.outputs["Fac"], mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    return m


def emission_material(name, rgb_lin, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb_lin, 1)
    em.inputs["Strength"].default_value = strength
    L.new(em.outputs[0], out.inputs["Surface"])
    return m


def halo_material(rgb_lin, strength):
    m = bpy.data.materials.new("halo")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    lw = N.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.5
    inv = N.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    L.new(lw.outputs["Facing"], inv.inputs[1])
    pw = N.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 6.0
    L.new(inv.outputs[0], pw.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb_lin, 1)
    em.inputs["Strength"].default_value = strength
    tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader")
    L.new(pw.outputs[0], mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    return m


def cherenkov_material(strength):
    """Volume emission, axial shape sin(pi * s) like the core power profile."""
    m = bpy.data.materials.new("cherenkov")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs[0])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = CORE_Z0
    mr.inputs["From Max"].default_value = CORE_Z1
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = math.pi
    L.new(sep.outputs["Z"], mr.inputs["Value"])
    sn = N.new("ShaderNodeMath"); sn.operation = "SINE"
    L.new(mr.outputs["Result"], sn.inputs[0])
    mul = N.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = strength
    L.new(sn.outputs[0], mul.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*hex_lin(PAL["cherenkov"]), 1)
    L.new(mul.outputs[0], em.inputs["Strength"])
    L.new(em.outputs[0], out.inputs["Volume"])
    return m


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    return sc


def build_vessel(mats, cutter):
    m_out, m_cut, m_clad, m_int = mats["steel_dark"], mats["cut"], mats["steel_clad"], mats["internals"]

    # Vessel body
    prof = arc(Z_BOT_C, R_OUT, -90, 0, 48) + [
        (R_OUT, 8.85), (2.62, 9.0), (2.62, 10.5), (2.85, 10.62), (2.85, Z_FLANGE), (R_IN, Z_FLANGE)
    ] + arc(Z_BOT_C, R_IN, 0, -90, 48)
    body = revolve("vessel", prof)
    bores = [revolve(f"bore_{a}", [(0, 1.6), (0.375, 1.6), (0.375, 3.2), (0, 3.2)], 96,
                     **nozzle_frame(a, NOZZLE_Z)) for a in (A_IN, A_OUT)]
    apply_bool(body, bores + [cutter])

    def vessel_inner(c):
        if c.z >= Z_BOT_C:
            return math.hypot(c.x, c.y) < R_IN + 0.01 and c.z < Z_FLANGE - 0.01
        return (c - Vector((0, 0, Z_BOT_C))).length < R_IN + 0.01

    finish_mesh(body, [m_out, m_cut, m_clad], vessel_inner, bevel=0.015)

    # Closure head
    hprof = [(R_IN, 11.21), (2.85, 11.21), (2.85, Z_HEAD_C)] + arc(Z_HEAD_C, R_OUT, 0, 90, 48) \
        + arc(Z_HEAD_C, R_IN, 90, 0, 48)
    # arc(...R_OUT...) starts at (R_OUT, Z_HEAD_C): keep it, it closes the flange top
    head = revolve("head", hprof)
    apply_bool(head, [cutter])

    def head_inner(c):
        if c.z > Z_HEAD_C - 0.01:
            return (c - Vector((0, 0, Z_HEAD_C))).length < R_IN + 0.01
        return math.hypot(c.x, c.y) < R_IN + 0.01

    finish_mesh(head, [m_out, m_cut, m_clad], head_inner, bevel=0.015)

    # Nozzles (inlet = cold leg, outlet = hot leg), cut in half by the planes
    nprof = [(0.37, 2.30), (0.37, 4.6), (0.45, 4.6), (0.45, 3.95), (0.56, 3.75), (0.64, 2.95), (0.64, 2.30)]
    for a, nm in ((A_IN, "nozzle_in"), (A_OUT, "nozzle_out")):
        noz = revolve(nm, nprof, 128, **nozzle_frame(a, NOZZLE_Z))
        apply_bool(noz, [cutter])
        finish_mesh(noz, [m_out, m_cut, m_clad], lambda c, a=a: False, bevel=0.012)

    # Core barrel with its outlet opening and outlet insert
    bprof = [(1.86, 1.55), (1.92, 1.55), (1.92, 10.75), (2.19, 10.75), (2.19, 10.95), (1.86, 10.95)]
    barrel = revolve("barrel", bprof)
    hole = revolve("barrel_hole", [(0, 1.5), (0.37, 1.5), (0.37, 2.1), (0, 2.1)], 96,
                   **nozzle_frame(A_OUT, NOZZLE_Z))
    apply_bool(barrel, [hole, cutter])
    finish_mesh(barrel, [m_int, m_cut], None, bevel=0.008)
    ins = revolve("outlet_insert", [(0.37, 1.90), (0.37, 2.21), (0.46, 2.21), (0.46, 1.90)], 96,
                  **nozzle_frame(A_OUT, NOZZLE_Z))
    apply_bool(ins, [cutter])
    finish_mesh(ins, [m_int, m_cut], None, bevel=0.006)

    # Plates
    for nm, z0, z1 in (("lower_support", 1.55, 1.85), ("upper_core_plate", 6.05, 6.18),
                       ("upper_support", 10.35, 10.75)):
        p = revolve(nm, [(0, z0), (1.86, z0), (1.86, z1), (0, z1)])
        apply_bool(p, [cutter])
        finish_mesh(p, [m_int, m_cut], None, bevel=0.01)

    for o in bores + [hole]:
        bpy.data.objects.remove(o)


def build_core(mats):
    rows = [7, 11, 13, 13, 15, 15, 15, 15, 15, 15, 15, 13, 13, 11, 7]
    pitch, half = 0.215, 0.1025
    bm_f, bm_n = bmesh.new(), bmesh.new()
    for jj, cnt in enumerate(rows):
        j = jj - 7
        for i in range(-(cnt // 2), cnt // 2 + 1):
            x, y = i * pitch, j * pitch
            if in_wedge(x, y):
                continue
            hz = (5.70 - 1.95) / 2
            bmesh.ops.create_cube(bm_f, size=1.0, matrix=Matrix.Translation((x, y, 1.95 + hz))
                                  @ Matrix.Diagonal((2 * half, 2 * half, 2 * hz, 1)))
            for z0, z1, hh in ((5.72, 5.98, 0.097), (1.86, 1.95, 0.1)):
                bmesh.ops.create_cube(bm_n, size=1.0, matrix=Matrix.Translation((x, y, (z0 + z1) / 2))
                                      @ Matrix.Diagonal((2 * hh, 2 * hh, z1 - z0, 1)))
    f = obj_from_bm("fuel", bm_f)
    f.data.materials.append(mats["zirc"])
    b = f.modifiers.new("bevel", "BEVEL"); b.width = 0.006; b.segments = 2
    n = obj_from_bm("fuel_nozzles", bm_n)
    n.data.materials.append(mats["internals"])
    b = n.modifiers.new("bevel", "BEVEL"); b.width = 0.006; b.segments = 2

    # Guide tubes in the upper plenum (whole tubes, the cut quadrant is left empty)
    bm = bmesh.new()
    for i in range(-3, 4):
        for j in range(-3, 4):
            x, y = i * 0.43, j * 0.43
            if math.hypot(x, y) > 1.45 or in_wedge(x, y, 6):
                continue
            revolve_bm(bm, [(0, 6.18), (0.085, 6.18), (0.085, 10.35), (0, 10.35)], 32,
                       origin=Vector((x, y, 0)))
    g = obj_from_bm("guide_tubes", bm)
    g.data.materials.append(mats["internals"])
    g.data.polygons.foreach_set("use_smooth", [True] * len(g.data.polygons))
    g.data.set_sharp_from_angle(angle=math.radians(35))

    # Control rod drive housings on the head + flange nuts
    bm = bmesh.new()
    for i in range(-3, 4):
        for j in range(-3, 4):
            x, y = i * 0.43, j * 0.43
            r = math.hypot(x, y)
            if r > 1.5 or in_wedge(x, y, 4):
                continue
            zs = Z_HEAD_C + math.sqrt(R_OUT ** 2 - r ** 2) - 0.15
            revolve_bm(bm, [(0, zs), (0.052, zs), (0.052, 15.3), (0.072, 15.3), (0.072, 15.46), (0, 15.46)],
                       32, origin=Vector((x, y, 0)))
    for k in range(48):
        a = -180 + 360 * (k + 0.5) / 48
        if in_wedge(math.cos(math.radians(a)), math.sin(math.radians(a)), 2):
            continue
        p = cyl(2.64, a, 0)
        revolve_bm(bm, [(0, Z_HEAD_C), (0.085, Z_HEAD_C), (0.085, Z_HEAD_C + 0.2), (0, Z_HEAD_C + 0.2)], 24,
                   origin=p)
    c = obj_from_bm("crdm_nuts", bm)
    c.data.materials.append(mats["internals"])
    c.data.polygons.foreach_set("use_smooth", [True] * len(c.data.polygons))
    c.data.set_sharp_from_angle(angle=math.radians(35))

    # Cherenkov glow volume (full cylinder, visible in the open quadrant)
    v = revolve("cherenkov", [(0, CORE_Z0), (CORE_R, CORE_Z0), (CORE_R, CORE_Z1), (0, CORE_Z1)], 128)
    v.data.materials.append(mats["cherenkov"])


# ---------------------------------------------------------------------------
# Fake streamlines
# ---------------------------------------------------------------------------
def catmull(points, vals, n_per=20):
    P = [points[0] * 2 - points[1]] + points + [points[-1] * 2 - points[-2]]
    V = [vals[0]] + vals + [vals[-1]]
    op, ov = [], []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + max((p1 - p0).length, 1e-6) ** 0.5
        t2 = t1 + max((p2 - p1).length, 1e-6) ** 0.5
        t3 = t2 + max((p3 - p2).length, 1e-6) ** 0.5
        for k in range(n_per):
            t = t1 + (t2 - t1) * k / n_per
            A1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0))
            A2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1))
            A3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2))
            B1 = A1 * ((t2 - t) / (t2 - t0)) + A2 * ((t - t0) / (t2 - t0))
            B2 = A2 * ((t3 - t) / (t3 - t1)) + A3 * ((t - t1) / (t3 - t1))
            op.append(B1 * ((t2 - t) / (t2 - t1)) + B2 * ((t - t1) / (t2 - t1)))
            ov.append(V[i] + (V[i + 1] - V[i]) * k / n_per)
    op.append(P[-2].copy())
    ov.append(V[-2])
    return op, ov


def resample(pts, vals, step=0.03):
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = cum[-1]
    n = max(2, int(total / step))
    out_p, out_v, out_s = [], [], []
    j = 0
    for k in range(n + 1):
        s = total * k / n
        while j < len(cum) - 2 and cum[j + 1] < s:
            j += 1
        seg = max(cum[j + 1] - cum[j], 1e-9)
        w = (s - cum[j]) / seg
        out_p.append(pts[j].lerp(pts[j + 1], w))
        out_v.append(vals[j] + (vals[j + 1] - vals[j]) * w)
        out_s.append(s)
    return out_p, out_v, out_s


def build_path(group, r_c, phi_c, rnd):
    P, T = [], []

    def add(p, t=0.0):
        P.append(p)
        T.append(t)

    t_noise = rnd.uniform(0.0, 0.03)
    if group == "A":
        lo, vo = rnd.uniform(0.06, 0.26), rnd.uniform(-0.2, 0.2)
        u, tv = radial(A_IN), tangential(A_IN)
        for r in (4.5, 3.7, 2.9):
            add(u * r + tv * lo + Z_AXIS * (NOZZLE_Z + vo), t_noise)
        rd = rnd.uniform(2.0, 2.12)
        a0 = A_IN + math.degrees(lo / rd)
        phi_d = rnd.uniform(-133, -119)
        add(cyl(rd, a0, NOZZLE_Z + vo - 0.12), t_noise)
        for z, w in ((8.9, 0.45), (8.0, 0.8), (6.8, 0.95), (5.2, 1.0), (3.8, 1.0), (2.7, 1.0)):
            add(cyl(rd, a0 + (phi_d - a0) * w, z), t_noise)
    else:
        rd = rnd.uniform(2.0, 2.12)
        phi_d = rnd.uniform(-68, -50)
        add(cyl(rd, -26, 8.95), t_noise)
        add(cyl(rd, -34, 8.65), t_noise)
        for z, w in ((8.0, 0.55), (7.0, 0.85), (5.6, 1.0), (4.0, 1.0), (2.7, 1.0)):
            add(cyl(rd, -34 + (phi_d + 34) * w, z), t_noise)

    # Lower plenum: follow the bottom head, inner streamlines go deeper
    rho = rd - 0.2
    plenum = [g for g in (62, 44, 30) if rho * math.sin(math.radians(g)) > r_c + 0.3]
    for k, g in enumerate(plenum):
        w = (k + 1) / (len(plenum) + 2)
        gr = math.radians(g)
        add(cyl(rho * math.sin(gr), phi_d + (phi_c - phi_d) * w, Z_BOT_C - rho * math.cos(gr)), t_noise)
    rt = r_c + 0.12
    zt = Z_BOT_C - math.sqrt(max(rho ** 2 - rt ** 2, 0.0)) + 0.18
    add(cyl(rt, phi_d + (phi_c - phi_d) * 0.85, zt), t_noise)
    add(cyl(r_c, phi_c, 1.55), t_noise)

    # Core: heating with a cosine power shape, hotter at the centre
    t_max = 0.80 + 0.2 * math.cos(r_c / CORE_R * math.pi / 2) + rnd.uniform(-0.03, 0.03)
    ph = rnd.uniform(0, 6.28)
    for k in range(15):
        z = CORE_Z0 + (CORE_Z1 - CORE_Z0) * k / 14
        s = (z - CORE_Z0) / (CORE_Z1 - CORE_Z0)
        wig = 0.25 * math.sin(ph + 7 * s)
        add(cyl(r_c + 0.012 * math.cos(ph + 5 * s), phi_c + wig, z), t_noise + (t_max - t_noise) * 0.5 * (1 - math.cos(math.pi * s)))

    # Upper plenum: converge to the hot leg, mixing toward the mean temperature
    lo2, vo2 = rnd.uniform(0.06, 0.26), rnd.uniform(-0.2, 0.2)
    t_mix = 0.9
    add(cyl(r_c, phi_c, 6.35), t_max)
    a_end = A_OUT - math.degrees(lo2 / 1.95)
    for z, w, wt in ((7.4, 0.3, 0.3), (8.6, 0.72, 0.6)):
        add(cyl(r_c + (1.7 - r_c) * w, phi_c + (a_end - phi_c) * w, z + (NOZZLE_Z + vo2 - 9.6) * w),
            t_max + (t_mix - t_max) * wt)
    add(cyl(1.95, a_end, NOZZLE_Z + vo2), t_max + (t_mix - t_max) * 0.85)
    u, tv = radial(A_OUT), tangential(A_OUT)
    for r in (2.6, 3.4, 4.5):
        add(u * r - tv * lo2 + Z_AXIS * (NOZZLE_Z + vo2), t_mix)

    pts, vals = catmull(P, T)
    return resample(pts, vals)


def tube_bm(bm, pts, radius, sides):
    """Sweep a circle along pts with parallel-transport frames. Returns vertex count added."""
    n = len(pts)
    tang = []
    for i in range(n):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        tang.append((b - a).normalized())
    ref = Vector((0, 0, 1)) if abs(tang[0].z) < 0.9 else Vector((1, 0, 0))
    nrm = tang[0].cross(ref).normalized()
    rings = []
    for i in range(n):
        t = tang[i]
        nrm = (nrm - t * nrm.dot(t)).normalized()
        bin_ = t.cross(nrm)
        ring = []
        for k in range(sides):
            a = 2 * math.pi * k / sides
            ring.append(bm.verts.new(pts[i] + (nrm * math.cos(a) + bin_ * math.sin(a)) * radius))
        rings.append(ring)
    for i in range(n - 1):
        A, B = rings[i], rings[i + 1]
        for k in range(sides):
            k2 = (k + 1) % sides
            bm.faces.new((A[k], A[k2], B[k2], B[k]))
    return n * sides


def build_streamlines(mat):
    rnd = random.Random(11)
    lines = []
    # (group, r_core, phi_core)
    hero_spec = ("A", 1.25, -100.0)

    def proj(r, phi):
        # (screen x, depth toward camera) in the horizontal plane
        d = math.radians(phi - CAM_AZ)
        return r * math.sin(d), r * math.cos(d)

    hx, hd = proj(hero_spec[1], hero_spec[2])
    specs = []
    for group, n, lo_phi, hi_phi in (("A", 7, -124, -93), ("B", 6, -87, -57)):
        while sum(1 for sp in specs if sp[0] == group) < n:
            r, phi = rnd.uniform(0.5, 1.6), rnd.uniform(lo_phi, hi_phi)
            x, dep = proj(r, phi)
            if abs(x - hx) < 0.14 and dep > hd - 0.1:
                continue  # would pass in front of the molecule
            specs.append((group, r, phi))

    bm = bmesh.new()
    cols, fades, glows = [], [], []

    def emit(pts, temps, svals, radius, sides, glow, fade_fn):
        nv = tube_bm(bm, pts, radius, sides)
        total = svals[-1]
        for p, t, s in zip(pts, temps, svals):
            c = temp_color_lin(t)
            f = smoothstep(0.0, 0.7, s) * smoothstep(0.0, 0.7, total - s) * fade_fn(s)
            for _ in range(sides):
                cols.extend((*c, 1.0))
                fades.append(f)
                glows.append(glow)
        return nv

    for spec in specs:
        pts, temps, svals = build_path(*spec, rnd)
        emit(pts, temps, svals, 0.016, 8, 2.2, lambda s: 0.75)

    pts, temps, svals = build_path(*hero_spec, random.Random(5))
    # Molecule position: first point at z >= 4.1 after the lowest point of the path
    i_min = min(range(len(pts)), key=lambda i: pts[i].z)
    i_mol = next(i for i in range(i_min, len(pts)) if pts[i].z >= 4.1)
    s_mol = svals[i_mol]

    def hero_fade(s):
        if s <= s_mol:
            return 0.25 + 0.75 * smoothstep(s_mol - 7.0, s_mol, s)
        return 0.25 + 0.75 * (1 - smoothstep(s_mol, s_mol + 0.12, s))

    emit(pts, temps, svals, 0.026, 12, 9.0, hero_fade)
    ob = obj_from_bm("streamlines", bm)
    me = ob.data
    a = me.attributes.new("temp_col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", cols)
    a = me.attributes.new("fade", "FLOAT", "POINT"); a.data.foreach_set("value", fades)
    a = me.attributes.new("glow", "FLOAT", "POINT"); a.data.foreach_set("value", glows)
    me.materials.append(mat)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return pts[i_mol], temps[i_mol]


def build_molecule(pos):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=0.075,
                              matrix=Matrix.Translation(pos))
    core = obj_from_bm("molecule", bm)
    core.data.materials.append(emission_material("molecule", (1.0, 0.97, 0.92), 60.0))
    core.data.polygons.foreach_set("use_smooth", [True] * len(core.data.polygons))
    # Halo comes from the compositor bloom (a halo sphere left a dark ring)


# ---------------------------------------------------------------------------
# Lights, camera, render
# ---------------------------------------------------------------------------
def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def area_light(name, loc, target, size, power, rgb, size_y):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size, size_y
    ld.energy = power
    ld.color = rgb
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    look_at(ob, target)
    return ob


def setup_render(sc):
    sc.render.engine = "CYCLES"
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        cp.compute_device_type = "OPTIX"
        cp.refresh_devices()
        for d in cp.devices:
            d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"
    except Exception as exc:  # noqa: BLE001
        print("[test] GPU setup failed:", exc)
    sc.cycles.samples = 160 if PREVIEW else 640
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.01
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.denoising_use_gpu = True
    except Exception:
        pass
    sc.cycles.max_bounces = 8
    sc.cycles.transparent_max_bounces = 32
    sc.cycles.volume_bounces = 0
    sc.render.resolution_x, sc.render.resolution_y = 2160, 2700
    sc.render.resolution_percentage = 50 if PREVIEW else 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "16"
    vs = sc.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    vs.exposure = 0.0

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    bg_cam = wn["Background"]
    bg_cam.inputs["Color"].default_value = (*hex_lin(PAL["bg"]), 1)
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    wl.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = wn.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*hex_lin("#07090D"), 1)
    ramp.color_ramp.elements[1].position = 0.95
    ramp.color_ramp.elements[1].color = (*hex_lin("#5A6678"), 1)
    mr = wn.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1.0
    mr.inputs["From Max"].default_value = 1.0
    wl.new(sep.outputs["Z"], mr.inputs["Value"])
    wl.new(mr.outputs["Result"], ramp.inputs["Fac"])
    bg_ref = wn.new("ShaderNodeBackground")
    bg_ref.inputs["Strength"].default_value = 0.6
    wl.new(ramp.outputs["Color"], bg_ref.inputs["Color"])
    lp = wn.new("ShaderNodeLightPath")
    mix = wn.new("ShaderNodeMixShader")
    wl.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    wl.new(bg_ref.outputs[0], mix.inputs[1])
    wl.new(bg_cam.outputs[0], mix.inputs[2])
    wl.new(mix.outputs[0], wn["World Output"].inputs["Surface"])
    sc.world = world

    # Soft bloom in the compositor (scene-linear, before the view transform)
    try:
        ng = bpy.data.node_groups.new("comp", "CompositorNodeTree")
        sc.compositing_node_group = ng
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        gl = ng.nodes.new("CompositorNodeGlare")
        out = ng.nodes.new("NodeGroupOutput")
        for v in ("Bloom", "BLOOM"):
            try:
                gl.inputs["Type"].default_value = v
                break
            except Exception:
                continue
        for k, v in (("Threshold", 1.2), ("Strength", 0.4), ("Size", 0.55), ("Quality", "High")):
            try:
                gl.inputs[k].default_value = v
            except Exception as exc:  # noqa: BLE001
                print("[test] glare input", k, exc)
        ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
        ng.links.new(gl.outputs["Image"], out.inputs[0])
        sc.render.use_compositing = True
    except Exception as exc:  # noqa: BLE001
        print("[test] compositor bloom skipped:", exc)


def main():
    sc = reset_scene()
    mats = {k: principled(k, PAL[k], *v) for k, v in {
        "steel_dark": (1.0, 0.42), "steel_clad": (1.0, 0.3), "internals": (1.0, 0.34),
        "cut": (0.0, 0.62)}.items()}
    mats["zirc"] = fuel_material()
    mats["cherenkov"] = cherenkov_material(0.32)

    cutter = wedge_cutter()
    build_vessel(mats, cutter)
    bpy.data.objects.remove(cutter)
    build_core(mats)
    mol_pos, mol_t = build_streamlines(stream_material())
    build_molecule(mol_pos)
    print("[test] molecule at", tuple(round(v, 2) for v in mol_pos), "T=", round(mol_t, 2))

    target = Vector((0, 0, 7.7))
    az, el, dist = math.radians(CAM_AZ), math.radians(19), 27.5
    cam_d = bpy.data.cameras.new("cam")
    cam_d.lens = 50
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 24 * 1.5
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    cam.location = target + Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist
    look_at(cam, target)
    sc.camera = cam

    area_light("key", (-12, -14, 20), (0, 0, 7), 10, 4200, (1.0, 0.93, 0.84), 4)
    area_light("rim_l", (-13, 7, 9), (0, 0, 8), 1.6, 5200, (0.75, 0.84, 1.0), 15)
    area_light("rim_r", (13, 6, 10), (0, 0, 8), 1.6, 5200, (1.0, 0.95, 0.9), 15)
    area_light("fill", (9, -16, 4), (0, 0, 6), 8, 700, (0.95, 0.96, 1.0), 5)

    setup_render(sc)

    # Export the temperature colormap (sRGB) for the legend drawn in post
    cmap = [[l2s(c) for c in temp_color_lin(i / 255)] for i in range(256)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(os.path.join(os.path.dirname(OUT), "colormap.json"), "w") as fh:
        json.dump(cmap, fh)

    sc.render.filepath = OUT
    bpy.ops.render.render(write_still=True)
    print("[test] wrote", OUT)


main()
