"""Film v4, spec section 7: liquid water as a medium, steam as bubbles.

ONE liquid colour for the whole film (LIQUID_RGB): temperature stays on the molecules. The liquid is a translucent, slightly blue
volume (absorption + faint self emission, a soft pattern that drifts with the flow) inside the equipment, clipped by the same plane as
the steel (the front of the volume IS the cut plane, plus a lightly lit translucent face on it). Steam is a hole in that medium: bubbles
with a bright silvery rim and a clear inside. Everything is a pure function of the frame (no state between frames).
"""
import math

import bpy
import numpy as np

import fx as FX

LIQUID_RGB = (0.16, 0.50, 0.82)             # linear, the colour of the liquid (never changes with the temperature)
RIM_RGB = (0.90, 0.95, 1.00)                # silvery rim of the bubbles (total reflection at the interface)
FILL_RGB = (0.45, 0.70, 0.90)

# density of the molecule crowds (kg/m3 at 67 bar, spec 7) and the packing they imply
RHO_LIQUID, RHO_STEAM, RHO_PRIMARY = 745.0, 35.5, 705.0


def log(*a):
    print("[liquid]", *a, flush=True)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def medium_material(name, sigma, emit, noise_scale, noise_amp=0.35, absorb=(0.55, 0.82, 1.0), tint=LIQUID_RGB, stretch=(1.0, 1.0, 1.0), milk=None):
    """Volume shader of the liquid: absorption (red first) and a faint self emission, both modulated by a soft noise that drifts
    (the 'refraction pattern'). sigma: absorption density (1/m). emit: emission strength. noise_scale: 1/m."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = stretch
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = noise_scale
    nz.inputs["Detail"].default_value = 2.0
    nz.inputs["Roughness"].default_value = 0.55
    rm = nt.nodes.new("ShaderNodeMapRange")
    rm.inputs["From Min"].default_value, rm.inputs["From Max"].default_value = 0.30, 0.70
    rm.inputs["To Min"].default_value, rm.inputs["To Max"].default_value = 1.0 - noise_amp, 1.0 + noise_amp
    rm.clamp = True
    ab = nt.nodes.new("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (*absorb, 1.0)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = sigma
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*tint, 1.0)
    mul2 = nt.nodes.new("ShaderNodeMath")
    mul2.operation = "MULTIPLY"
    mul2.inputs[1].default_value = emit
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], rm.inputs["Value"])
    nt.links.new(rm.outputs["Result"], mul.inputs[0])
    nt.links.new(mul.outputs[0], ab.inputs["Density"])
    nt.links.new(rm.outputs["Result"], mul2.inputs[0])
    nt.links.new(mul2.outputs[0], em.inputs["Strength"])
    nt.links.new(ab.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    last = add
    if milk is not None:
        # Film v4 (spec 1): the water gets milkier with the height (1D void fraction, a ramp in world z from z0 to z1 with the end value 'frac' of the full
        # milk), paler and a little denser, modulated by the same drifting noise: no particle at all, so nothing can sizzle in a wide shot.
        z0, z1, stops, sc_density = milk                  # stops: list of (position 0..1 along z0..z1, milk value 0..1), e.g. the 1D void fraction normalised
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sp = nt.nodes.new("ShaderNodeSeparateXYZ")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = z0, z1
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.0, 1.0
        mr.clamp = True
        cr = nt.nodes.new("ShaderNodeValToRGB")
        cr.color_ramp.elements[0].position, cr.color_ramp.elements[0].color = stops[0][0], (stops[0][1],) * 3 + (1.0,)
        cr.color_ramp.elements[1].position, cr.color_ramp.elements[1].color = stops[-1][0], (stops[-1][1],) * 3 + (1.0,)
        for pos_, val_ in stops[1:-1]:
            e_ = cr.color_ramp.elements.new(pos_)
            e_.color = (val_, val_, val_, 1.0)
        mk = nt.nodes.new("ShaderNodeMath")
        mk.operation = "MULTIPLY"
        nt.links.new(geo.outputs["Position"], sp.inputs["Vector"])
        nt.links.new(sp.outputs["Z"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], cr.inputs["Fac"])
        nt.links.new(cr.outputs["Color"], mk.inputs[0])
        nt.links.new(rm.outputs["Result"], mk.inputs[1])
        sc_ = nt.nodes.new("ShaderNodeVolumeScatter")
        sc_.inputs["Color"].default_value = (0.80, 0.90, 1.0, 1.0)
        sc_.inputs["Anisotropy"].default_value = 0.2
        dm = nt.nodes.new("ShaderNodeMath")
        dm.operation = "MULTIPLY"
        dm.inputs[1].default_value = sc_density
        nt.links.new(mk.outputs[0], dm.inputs[0])
        nt.links.new(dm.outputs[0], sc_.inputs["Density"])
        emm = nt.nodes.new("ShaderNodeEmission")
        emm.inputs["Color"].default_value = (0.62, 0.78, 0.92, 1.0)
        dm2 = nt.nodes.new("ShaderNodeMath")
        dm2.operation = "MULTIPLY"
        dm2.inputs[1].default_value = emit * 2.2
        nt.links.new(mk.outputs[0], dm2.inputs[0])
        nt.links.new(dm2.outputs[0], emm.inputs["Strength"])
        a2 = nt.nodes.new("ShaderNodeAddShader")
        a3 = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(add.outputs[0], a2.inputs[0])
        nt.links.new(sc_.outputs[0], a2.inputs[1])
        nt.links.new(a2.outputs[0], a3.inputs[0])
        nt.links.new(emm.outputs[0], a3.inputs[1])
        last = a3
    nt.links.new(last.outputs[0], out.inputs["Volume"])
    m["map_node"] = mp.name
    return m


def backdrop_material(name, base, e_w, e_v, rgb, scale=90.0, amp=0.18, stretch=0.25):
    """Film v4, boiling close-up: ONE blue for all the liquid, on the backdrop of the water AND on the inside of the cut tube (same material, so the same
    tone and brightness inside and outside the tube). Flat emission of colour rgb, modulated by a soft noise of the position in the plane of the cut
    (u across the tubes, v along them) that drifts with the flow (Mapping Location, see Liquid.drift). The tubes in front of the backdrop stay steel."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial")
    geo = N.new("ShaderNodeNewGeometry")
    sub = N.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = tuple(float(x) for x in base)
    L.new(geo.outputs["Position"], sub.inputs[0])
    du = N.new("ShaderNodeVectorMath")
    du.operation = "DOT_PRODUCT"
    du.inputs[1].default_value = tuple(float(x) for x in e_w)
    dv = N.new("ShaderNodeVectorMath")
    dv.operation = "DOT_PRODUCT"
    dv.inputs[1].default_value = tuple(float(x) for x in e_v)
    L.new(sub.outputs[0], du.inputs[0])
    L.new(sub.outputs[0], dv.inputs[0])
    cb = N.new("ShaderNodeCombineXYZ")
    L.new(du.outputs["Value"], cb.inputs["X"])
    L.new(dv.outputs["Value"], cb.inputs["Y"])
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, stretch, 1.0)
    L.new(cb.outputs[0], mp.inputs["Vector"])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 2.0
    nz.inputs["Roughness"].default_value = 0.55
    L.new(mp.outputs[0], nz.inputs["Vector"])
    rm = N.new("ShaderNodeMapRange")
    rm.inputs["From Min"].default_value, rm.inputs["From Max"].default_value = 0.30, 0.70
    rm.inputs["To Min"].default_value, rm.inputs["To Max"].default_value = 1.0 - amp, 1.0 + amp
    rm.clamp = True
    L.new(nz.outputs["Fac"], rm.inputs["Value"])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1.0)
    L.new(rm.outputs["Result"], em.inputs["Strength"])
    L.new(em.outputs[0], out.inputs["Surface"])
    m["map_node"] = mp.name
    return m


def face_material(name, alpha, tint=LIQUID_RGB, strength=0.9):
    """The cut face of the water: a lightly lit translucent blue sheet in the cut plane. Vertex value 'a' (0..1) modulates the opacity."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "a"
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*tint, 1.0)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = alpha
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(at.outputs["Fac"], mul.inputs[0])
    nt.links.new(mul.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    return m


def bubble_material(name, rim=1.0, fill=0.012, rim_pow=3.2, strength=6.0, glint=0.9):
    """Steam bubble seen in the liquid: a bright silvery rim (facing ratio, brighter on the upper left like a specular reflection of the key
    light) and an almost clear inside with a faint pale fill. Vertex value 'a' (0..1) is the visibility of the bubble."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes
    L = nt.links
    out = N.new("ShaderNodeOutputMaterial")
    geo = N.new("ShaderNodeNewGeometry")
    # facing = |N . I| (1 in the middle of the disc, 0 on the silhouette)
    dot = N.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    L.new(geo.outputs["Normal"], dot.inputs[0])
    L.new(geo.outputs["Incoming"], dot.inputs[1])
    ab = N.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    L.new(dot.outputs["Value"], ab.inputs[0])
    inv = N.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    L.new(ab.outputs[0], inv.inputs[1])
    pw = N.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = rim_pow
    L.new(inv.outputs[0], pw.inputs[0])
    # specular-like boost on the side of the key light (camera space normal, light from the upper left)
    vt = N.new("ShaderNodeVectorTransform")
    vt.vector_type = "NORMAL"
    vt.convert_from, vt.convert_to = "WORLD", "CAMERA"
    L.new(geo.outputs["Normal"], vt.inputs[0])
    ld = N.new("ShaderNodeVectorMath")
    ld.operation = "DOT_PRODUCT"
    ld.inputs[1].default_value = (-0.62, 0.62, 0.48)
    L.new(vt.outputs[0], ld.inputs[0])
    lk = N.new("ShaderNodeMapRange")
    lk.inputs["From Min"].default_value, lk.inputs["From Max"].default_value = -0.6, 0.9
    lk.inputs["To Min"].default_value, lk.inputs["To Max"].default_value = 0.45, 1.6
    lk.clamp = True
    L.new(ld.outputs["Value"], lk.inputs["Value"])
    rimv = N.new("ShaderNodeMath")
    rimv.operation = "MULTIPLY"
    L.new(pw.outputs[0], rimv.inputs[0])
    L.new(lk.outputs["Result"], rimv.inputs[1])
    # specular glint: a small bright spot on the side of the key light
    gl = N.new("ShaderNodeMapRange")
    gl.inputs["From Min"].default_value, gl.inputs["From Max"].default_value = 0.90, 0.985
    gl.inputs["To Min"].default_value, gl.inputs["To Max"].default_value = 0.0, 1.0
    gl.clamp = True
    L.new(ld.outputs["Value"], gl.inputs["Value"])
    gl2 = N.new("ShaderNodeMath")
    gl2.operation = "MULTIPLY"
    gl2.inputs[1].default_value = glint
    L.new(gl.outputs["Result"], gl2.inputs[0])
    rg = N.new("ShaderNodeMath")
    rg.operation = "ADD"
    L.new(rimv.outputs[0], rg.inputs[0])
    L.new(gl2.outputs[0], rg.inputs[1])
    # opacity = rim + glint + fill, times the visibility
    fil = N.new("ShaderNodeMath")
    fil.operation = "ADD"
    fil.inputs[1].default_value = fill
    L.new(rg.outputs[0], fil.inputs[0])
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = "a"
    op = N.new("ShaderNodeMath")
    op.operation = "MULTIPLY"
    op.use_clamp = True
    L.new(fil.outputs[0], op.inputs[0])
    L.new(at.outputs["Fac"], op.inputs[1])
    # colour: silver on the rim, pale blue inside
    cmix = N.new("ShaderNodeMix")
    cmix.data_type = "RGBA"
    cmix.inputs[6].default_value = (*FILL_RGB, 1.0)
    cmix.inputs[7].default_value = (*RIM_RGB, 1.0)
    cl = N.new("ShaderNodeMath")
    cl.operation = "MULTIPLY"
    cl.use_clamp = True
    cl.inputs[1].default_value = 1.6
    cl.inputs[1].default_value = 2.5
    L.new(rg.outputs[0], cl.inputs[0])
    L.new(cl.outputs[0], cmix.inputs[0])
    em = N.new("ShaderNodeEmission")
    L.new(cmix.outputs[2], em.inputs["Color"])
    em.inputs["Strength"].default_value = strength
    tr = N.new("ShaderNodeBsdfTransparent")
    mix = N.new("ShaderNodeMixShader")
    L.new(op.outputs[0], mix.inputs[0])
    L.new(tr.outputs[0], mix.inputs[1])
    L.new(em.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = True
    return m


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def box_mesh(origin, eu, ev, ew, lu, lv, lw):
    """Closed box from origin along the three axes (unit vectors eu, ev, ew) with the extents lu = (u0, u1), lv, lw."""
    V = []
    for u in lu:
        for v in lv:
            for w in lw:
                V.append(origin + eu * u + ev * v + ew * w)
    V = np.array(V)
    # index = 4*iu + 2*iv + iw
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = []
    for q in quads:
        F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return V, np.array(F, np.int32)


def sphere_set(centers, radii, vis, sub=2):
    """Merged icospheres. Returns V, F and the per point visibility 'a'."""
    sv, sf = FX.unit_sphere(sub)
    n = len(centers)
    V = (sv[None] * np.asarray(radii, float)[:, None, None] + np.asarray(centers, float)[:, None, :]).reshape(-1, 3)
    F = (sf[None] + (np.arange(n) * len(sv))[:, None, None]).reshape(-1, 3)
    A = np.repeat(np.asarray(vis, float), len(sv))
    return V, F, A


# ---------------------------------------------------------------------------
# Scene objects
# ---------------------------------------------------------------------------
class Liquid:
    """The medium of one liquid region: a volume object (front face = the cut plane), its cut face sheet and the bubbles."""

    def __init__(self, A, tag, sigma, emit, noise_scale, noise_amp=0.35, face_alpha=0.10, face_strength=0.9, absorb=(0.55, 0.82, 1.0), stretch=(1.0, 1.0, 1.0), milk=None):
        self.A, self.tag = A, tag
        self.col = FX.fx_collection()
        self.mat = medium_material(f"liq_medium_{tag}", sigma, emit, noise_scale, noise_amp, absorb, stretch=stretch, milk=milk)
        self.vol = FX.new_object(f"liq_medium_{tag}", self.col, self.mat)
        self.face_mat = face_material(f"liq_face_{tag}", face_alpha, strength=face_strength)
        self.face = FX.new_object(f"liq_face_{tag}", self.col, self.face_mat)
        self.bub_mat = bubble_material(f"liq_bubble_{tag}")
        self.bub = FX.new_object(f"liq_bubbles_{tag}", self.col, self.bub_mat)
        for ob in (self.vol, self.face, self.bub):
            ob.visible_shadow = False
            ob.visible_glossy = False
            ob.hide_render = True
        self.map_node = self.mat.node_tree.nodes[self.mat["map_node"]]

    def hide(self):
        for ob in (self.vol, self.face, self.bub):
            ob.hide_render = True

    def set_volume(self, V, F):
        FX.set_mesh(self.vol, V, F, smooth=False)
        self.vol.hide_render = False

    def set_face(self, V, F, a=None):
        FX.set_mesh(self.face, V, F, {"a": (np.ones(len(V)) if a is None else a, "FLOAT")}, smooth=False)
        self.face.hide_render = False

    def set_bubbles(self, centers, radii, vis, sub=2):
        if len(centers) == 0:
            self.bub.hide_render = True
            return
        V, F, Aa = sphere_set(centers, radii, vis, sub)
        FX.set_mesh(self.bub, V, F, {"a": (Aa, "FLOAT")}, smooth=True)
        self.bub.hide_render = False

    def drift(self, loc):
        """Offset of the noise pattern (world meters): the pattern moves with the liquid."""
        self.map_node.inputs["Location"].default_value = tuple(float(x) for x in loc)


STATE = {"range_set": False}
ANCHORS = {}                    # leader anchors of the frame (pixels of the 2160 x 2700 render), filled by the scenes and dumped by animate.py (R10)


def set_volume_range(near, far, samples=64, tile="4", dist=0.2):
    """Per frame depth range of the Eevee volumetrics (the plant default is a 3 km range for the plume: far too coarse for a slab)."""
    STATE["range_set"] = True
    sc = bpy.context.scene
    ev = sc.eevee
    ev.use_volume_custom_range = True
    ev.volumetric_start = max(float(near), 1e-4)
    ev.volumetric_end = float(far)
    ev.volumetric_samples = int(samples)
    ev.volumetric_tile_size = tile
    ev.volumetric_sample_distribution = dist


def restore_volume_range():
    STATE["range_set"] = False
    ev = bpy.context.scene.eevee
    ev.use_volume_custom_range = True
    ev.volumetric_start = 0.05
    ev.volumetric_end = 3000.0
    ev.volumetric_tile_size = "4"
    ev.volumetric_samples = 96
    ev.volumetric_sample_distribution = 0.8


def project_px(cam, tgt, lens, shift, p):
    """Pixel (of the 2160 x 2700 frame) and depth of a world point, same camera model as compose.project."""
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
    return [(x * 0.5 + 0.5) * 2160, (0.5 - y * 0.5) * 2700, dep]
