"""Site and cooling tower of the whole plant film (Blender's Python).

Contract: spec/plant.md and spec/w_site.md. Module name: "site".

    blender -b --factory-startup -P blender/plant/site.py -- --still NAME [--preview]
    blender -b --factory-startup -P blender/plant/site.py -- --no-render

Stills: street, aerial, tower_cut, fill_detail, plume (and "all"). Azimuths use the math convention of the site frame
(angle from +x, counter clockwise, so -80 deg looks from the south, as `site.film_cameras.overview_az_deg`), also for
`ambient.wind_toward_deg`.
Everything geometric is read from data/plant.json at run time (PL, tower_radius); own values live in params_site.json.
"""
import math
import os
import random
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import lib3d as L3  # noqa: E402
from common import PL, P, arg, coll, put  # noqa: E402
from pwr.geom import tower_radius  # noqa: E402

MODULE = "site"
ROOT = C.ROOT
PARAMS = L3.Params(os.path.join(HERE, "params_site.json"))
p_ = PARAMS
GRADE = float(C.GRADE_Z)
T0 = time.time()


def log(*a):
    print(f"[site {time.time() - T0:6.1f}s]", *a, flush=True)


def V(*a):
    return Vector(a)


def ang(deg):
    """Unit vector (x, y) of an azimuth in degrees (math convention)."""
    r = math.radians(deg)
    return Vector((math.cos(r), math.sin(r), 0.0))


# ---------------------------------------------------------------------------
# Plant values (read at run time) and own parameters
# ---------------------------------------------------------------------------
def CT(key):
    return PL("cooling_tower." + key)


def zg(h):
    """Height above grade -> z of the site frame."""
    return GRADE + h


def tower_center():
    xy = PL("site.cooling_tower_center_xy")
    return Vector((xy[0], xy[1], 0.0))


CAM_AZ = float(PL("site.film_cameras")["overview_az_deg"])  # -80: south
CUT_HALF = p_("tower.cut_half_angle_deg", 52.0, "half angle of the removable tower sector (about a quadrant plus margin)")
MAIN0_AZ = CAM_AZ  # main spray header facing the south cameras


# ---------------------------------------------------------------------------
# Mesh builder
# ---------------------------------------------------------------------------
class MB:
    """bmesh with named material slots; boxes, cylinders and grids in a few lines."""

    def __init__(self):
        self.bm = bmesh.new()
        self.mats = []

    def mi(self, name):
        if name not in self.mats:
            self.mats.append(name)
        return self.mats.index(name)

    def v(self, p):
        return self.bm.verts.new(p)

    def quad(self, a, b, c, d, mat):
        try:
            f = self.bm.faces.new((a, b, c, d))
        except ValueError:
            return None
        f.material_index = self.mi(mat)
        return f

    def tri(self, a, b, c, mat):
        try:
            f = self.bm.faces.new((a, b, c))
        except ValueError:
            return None
        f.material_index = self.mi(mat)
        return f

    def box(self, c, size, rot=0.0, mat="concrete", caps=(True, True), tilt=None):
        """Box centered at c (Vector or tuple), size (sx, sy, sz), rotated by rot degrees about z (or full matrix tilt)."""
        c = Vector(c)
        sx, sy, sz = size[0] / 2, size[1] / 2, size[2] / 2
        M = tilt if tilt is not None else Matrix.Rotation(math.radians(rot), 3, "Z")
        vs = [self.v(c + M @ Vector((x * sx, y * sy, z * sz))) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        # index = x + 2 y + 4 z
        q = [(0, 2, 3, 1, caps[0]), (4, 5, 7, 6, caps[1]), (0, 1, 5, 4, True), (2, 6, 7, 3, True),
             (0, 4, 6, 2, True), (1, 3, 7, 5, True)]
        for a, b, cc, d, ok in q:
            if ok:
                self.quad(vs[a], vs[b], vs[cc], vs[d], mat)
        return vs

    def cyl(self, p0, p1, r0, r1=None, sides=12, mat="steel_structure", caps=True):
        """Cone frustum from p0 to p1."""
        p0, p1 = Vector(p0), Vector(p1)
        r1 = r0 if r1 is None else r1
        ax = (p1 - p0)
        if ax.length < 1e-9:
            return
        ax.normalize()
        ref = Vector((0, 0, 1)) if abs(ax.z) < 0.95 else Vector((1, 0, 0))
        e1 = ax.cross(ref).normalized()
        e2 = ax.cross(e1)
        ring0, ring1 = [], []
        for k in range(sides):
            a = 2 * math.pi * k / sides
            d = e1 * math.cos(a) + e2 * math.sin(a)
            ring0.append(self.v(p0 + d * r0))
            ring1.append(self.v(p1 + d * r1))
        for k in range(sides):
            k2 = (k + 1) % sides
            self.quad(ring0[k], ring0[k2], ring1[k2], ring1[k], mat)
        if caps:
            if r0 > 0:
                try:
                    f = self.bm.faces.new(ring0[::-1])
                    f.material_index = self.mi(mat)
                except ValueError:
                    pass
            if r1 > 0:
                try:
                    f = self.bm.faces.new(ring1)
                    f.material_index = self.mi(mat)
                except ValueError:
                    pass

    def tube(self, pts, r, sides=14, mat="steel_clad"):
        """Pipe swept along pts (list of Vectors, already dense)."""
        before = len(self.bm.faces)
        L3.tube_bm(self.bm, [Vector(p) for p in pts], r, sides)
        self.bm.faces.ensure_lookup_table()
        mi = self.mi(mat)
        for f in self.bm.faces[before:]:
            f.material_index = mi

    def finish(self, name, part, mats, smooth=True, module=MODULE):
        bm = self.bm
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        coll(module, part).objects.link(ob)
        for m in self.mats:
            me.materials.append(mats[m])
        if smooth:
            L3.smooth_sharp(ob, 38)
        return ob


def merge_to_coll(ob, part):
    return put(ob, MODULE, part)


def noise_vec(seed, n):
    rng = np.random.default_rng(seed)
    return rng.random(n)


# ---------------------------------------------------------------------------
# Materials (own ones; the shared ones come from common.materials())
# ---------------------------------------------------------------------------
def _new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    return m, nt, nt.nodes, nt.links


def _noise(nodes, links, coord, scale, detail=3.0, rough=0.55, mapping=None):
    n = nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    if mapping is not None:
        links.new(mapping.outputs["Vector"], n.inputs["Vector"])
    else:
        links.new(coord, n.inputs["Vector"])
    return n


def _mapping(nodes, links, coord, scale=(1, 1, 1), loc=(0, 0, 0)):
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    mp.inputs["Location"].default_value = loc
    links.new(coord, mp.inputs["Vector"])
    return mp


def _mix_in(node, name):
    """Color socket A or B of a Mix node (RGBA)."""
    return [i for i in node.inputs if i.name == name and i.type == "RGBA"][0]


def _ramp(nodes, links, fac, stops):
    r = nodes.new("ShaderNodeValToRGB")
    els = r.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for e, (pos, col) in zip(els, stops):
        e.position = pos
        e.color = col if len(col) == 4 else (*col, 1.0)
    links.new(fac, r.inputs["Fac"])
    return r


def _maprange(nodes, links, val, a, b, c, d, clamp=True):
    m = nodes.new("ShaderNodeMapRange")
    m.clamp = clamp
    m.inputs["From Min"].default_value = a
    m.inputs["From Max"].default_value = b
    m.inputs["To Min"].default_value = c
    m.inputs["To Max"].default_value = d
    links.new(val, m.inputs["Value"])
    return m.outputs["Result"]


def _math(nodes, links, op, a, b=None, c=None):
    m = nodes.new("ShaderNodeMath")
    m.operation = op
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            m.inputs[i].default_value = x
        else:
            links.new(x, m.inputs[i])
    return m.outputs[0]


def mat_tower_concrete():
    """Tower shell: brightest surface, large tone variation, vertical streaks, construction lift joints, darker foot."""
    ex = C.PLANT["exterior"]["concrete_tower"]
    m, nt, n, l = _new_mat("site_tower_concrete")
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.86
    b.inputs["Specular IOR Level"].default_value = 0.25
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(tc.outputs["Object"], sep.inputs[0])
    big = _noise(n, l, tc.outputs["Object"], 0.035, 4.0, 0.6)
    streak_map = _mapping(n, l, tc.outputs["Object"], (1.6, 1.6, 0.045))
    streak = _noise(n, l, None, 1.0, 4.0, 0.62, mapping=streak_map)
    fine = _noise(n, l, tc.outputs["Object"], 60.0, 2.0, 0.5)
    fr = _math(n, l, "FRACT", _math(n, l, "DIVIDE", sep.outputs["Z"], 2.7))
    line = _maprange(n, l, fr, 0.0, 0.012, 1.0, 0.0)
    line2 = _maprange(n, l, fr, 0.985, 1.0, 0.0, 1.0)
    joint = _math(n, l, "MAXIMUM", line, line2)
    foot = _maprange(n, l, sep.outputs["Z"], GRADE, GRADE + 45.0, 0.62, 1.0)
    top = _maprange(n, l, sep.outputs["Z"], GRADE + 150.0, GRADE + 168.0, 1.0, 1.07)
    tone = _maprange(n, l, big.outputs["Fac"], 0.3, 0.7, 0.93, 1.05)
    stk = _maprange(n, l, streak.outputs["Fac"], 0.35, 0.65, 0.9, 1.02)
    jt = _math(n, l, "SUBTRACT", 1.0, _math(n, l, "MULTIPLY", joint, 0.22))
    k = _math(n, l, "MULTIPLY", _math(n, l, "MULTIPLY", tone, stk),
              _math(n, l, "MULTIPLY", jt, _math(n, l, "MULTIPLY", foot, top)))
    col = n.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.blend_type = "MULTIPLY"
    col.inputs["Factor"].default_value = 1.0
    _mix_in(col, "A").default_value = (*L3.hex_lin(ex), 1.0)
    kk = n.new("ShaderNodeCombineXYZ")
    for i in range(3):
        l.new(k, kk.inputs[i])
    l.new(kk.outputs[0], _mix_in(col, "B"))
    l.new(col.outputs["Result"], b.inputs["Base Color"])
    hgt = _math(n, l, "ADD", _math(n, l, "MULTIPLY", fine.outputs["Fac"], 0.35), _math(n, l, "MULTIPLY", joint, -0.8))
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.03
    l.new(hgt, bump.inputs["Height"])
    l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_ground(name, hex_a, hex_b, patch=0.02, fine=18.0, rough=0.95, bump=0.25, stones=False, fields=False):
    m, nt, n, l = _new_mat(name)
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = 0.2
    tc = n.new("ShaderNodeTexCoord")
    n1 = _noise(n, l, tc.outputs["Object"], patch, 5.0, 0.6)
    n2 = _noise(n, l, tc.outputs["Object"], patch * 9.0, 3.0, 0.5)
    mixf = _math(n, l, "ADD", _math(n, l, "MULTIPLY", n1.outputs["Fac"], 0.65), _math(n, l, "MULTIPLY", n2.outputs["Fac"], 0.35))
    ramp = _ramp(n, l, _maprange(n, l, mixf, 0.3, 0.7, 0.0, 1.0),
                 [(0.0, L3.hex_lin(hex_a)), (1.0, L3.hex_lin(hex_b))])
    if fields:  # field patches: Voronoi cells (straight edges), each with its own tone and a slight warm or cool tint
        vo = n.new("ShaderNodeTexVoronoi")
        vo.feature = "F1"
        vo.inputs["Scale"].default_value = 0.0042
        vo.inputs["Randomness"].default_value = 0.9
        l.new(tc.outputs["Object"], vo.inputs["Vector"])
        sepc = n.new("ShaderNodeSeparateColor")
        l.new(vo.outputs["Color"], sepc.inputs["Color"])
        tone = _maprange(n, l, sepc.outputs["Red"], 0.0, 1.0, 0.55, 1.55)
        warm = _maprange(n, l, sepc.outputs["Green"], 0.0, 1.0, 0.0, 1.0)
        fm = n.new("ShaderNodeMix")
        fm.data_type = "RGBA"
        fm.blend_type = "MULTIPLY"
        fm.inputs["Factor"].default_value = 1.0
        l.new(ramp.outputs["Color"], _mix_in(fm, "A"))
        tint = n.new("ShaderNodeCombineColor")
        l.new(_math(n, l, "MULTIPLY", tone, _maprange(n, l, warm, 0.0, 1.0, 1.12, 0.92)), tint.inputs["Red"])
        l.new(tone, tint.inputs["Green"])
        l.new(_math(n, l, "MULTIPLY", tone, _maprange(n, l, warm, 0.0, 1.0, 0.85, 1.05)), tint.inputs["Blue"])
        l.new(tint.outputs["Color"], _mix_in(fm, "B"))
        l.new(fm.outputs["Result"], b.inputs["Base Color"])
    else:
        l.new(ramp.outputs["Color"], b.inputs["Base Color"])
    if stones:
        v = n.new("ShaderNodeTexVoronoi")
        v.inputs["Scale"].default_value = fine
        l.new(tc.outputs["Object"], v.inputs["Vector"])
        h = v.outputs["Distance"]
    else:
        f = _noise(n, l, tc.outputs["Object"], fine, 4.0, 0.6)
        h = f.outputs["Fac"]
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = 0.05
    l.new(h, bp.inputs["Height"])
    l.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_road(name, hexc, rough=0.62):
    m, nt, n, l = _new_mat(name)
    b = n["Principled BSDF"]
    tc = n.new("ShaderNodeTexCoord")
    n1 = _noise(n, l, tc.outputs["Object"], 0.12, 4.0, 0.55)
    n2 = _noise(n, l, tc.outputs["Object"], 14.0, 3.0, 0.6)
    base = L3.hex_lin(hexc)
    ramp = _ramp(n, l, _maprange(n, l, n1.outputs["Fac"], 0.3, 0.7, 0.0, 1.0),
                 [(0.0, tuple(c * 0.8 for c in base)), (1.0, tuple(c * 1.25 for c in base))])
    l.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Specular IOR Level"].default_value = 0.45
    rr = _maprange(n, l, n1.outputs["Fac"], 0.35, 0.65, rough - 0.12, rough + 0.2)
    l.new(rr, b.inputs["Roughness"])
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.2
    bp.inputs["Distance"].default_value = 0.02
    l.new(n2.outputs["Fac"], bp.inputs["Height"])
    l.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_basin_water():
    m, nt, n, l = _new_mat("site_basin_water")
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*L3.hex_lin("#17404D"), 1)
    b.inputs["Roughness"].default_value = 0.07
    b.inputs["Specular IOR Level"].default_value = 0.7
    b.inputs["IOR"].default_value = 1.33
    tc = n.new("ShaderNodeTexCoord")
    mp = _mapping(n, l, tc.outputs["Object"], (0.9, 0.55, 1.0))
    w1 = _noise(n, l, None, 1.4, 4.0, 0.55, mapping=mp)
    w2 = _noise(n, l, tc.outputs["Object"], 9.0, 3.0, 0.5)
    h = _math(n, l, "ADD", _math(n, l, "MULTIPLY", w1.outputs["Fac"], 0.8), _math(n, l, "MULTIPLY", w2.outputs["Fac"], 0.25))
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.35
    bp.inputs["Distance"].default_value = 0.08
    l.new(h, bp.inputs["Height"])
    l.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_fill(name, hexc, rough=0.5):
    m, nt, n, l = _new_mat(name)
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*L3.hex_lin(hexc), 1)
    b.inputs["Roughness"].default_value = rough
    tc = n.new("ShaderNodeTexCoord")
    f = _noise(n, l, tc.outputs["Object"], 260.0, 2.0, 0.5)
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.05
    bp.inputs["Distance"].default_value = 0.002
    l.new(f.outputs["Fac"], bp.inputs["Height"])
    l.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_alpha(name, hexc, alpha, rough=0.3):
    m, nt, n, l = _new_mat(name)
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*L3.hex_lin(hexc), 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    try:
        m.surface_render_method = "BLENDED"
    except Exception:
        pass
    return m


def mat_water_film():
    """Thin water film on a fill sheet: glossy, glassy, patchy coverage (rivulets stretched along the flow)."""
    m, nt, n, l = _new_mat("site_water_film")
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.9, 0.96, 1.0, 1)
    b.inputs["Roughness"].default_value = 0.01
    b.inputs["IOR"].default_value = 1.33
    b.inputs["Transmission Weight"].default_value = 1.0
    b.inputs["Specular IOR Level"].default_value = 0.6
    tc = n.new("ShaderNodeTexCoord")
    mp = _mapping(n, l, tc.outputs["Object"], (9.0, 9.0, 1.4))
    s1 = _noise(n, l, None, 1.0, 1.0, 0.4, mapping=mp)
    cov = _maprange(n, l, s1.outputs["Fac"], 0.12, 0.30, 0.0, 1.0)
    bp = n.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.0
    bp.inputs["Distance"].default_value = 0.002
    l.new(s1.outputs["Fac"], bp.inputs["Height"])
    l.new(bp.outputs["Normal"], b.inputs["Normal"])
    try:
        m.surface_render_method = "BLENDED"
    except Exception:
        pass
    return m


def mat_droplet():
    m = L3.principled("site_droplet", "#E8F2FA", 0.0, 0.03)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Transmission Weight"].default_value = 1.0
    b.inputs["Specular IOR Level"].default_value = 1.0
    b.inputs["IOR"].default_value = 1.33
    return m


def mat_fence_mesh():
    m, nt, n, l = _new_mat("site_fence_mesh")
    b = n["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*L3.hex_lin("#8A9096"), 1)
    b.inputs["Metallic"].default_value = 0.9
    b.inputs["Roughness"].default_value = 0.4
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(tc.outputs["Object"], sep.inputs[0])
    s = _math(n, l, "ADD", sep.outputs["X"], sep.outputs["Y"])
    a1 = _math(n, l, "ABSOLUTE", _math(n, l, "SINE", _math(n, l, "MULTIPLY", _math(n, l, "ADD", s, sep.outputs["Z"]), 2 * math.pi / 0.07)))
    d = _math(n, l, "ADD", s, _math(n, l, "MULTIPLY", sep.outputs["Z"], -1.0))
    a2 = _math(n, l, "ABSOLUTE", _math(n, l, "SINE", _math(n, l, "MULTIPLY", d, 2 * math.pi / 0.07)))
    wires = _math(n, l, "MAXIMUM", _maprange(n, l, a1, 0.9, 0.99, 0.0, 1.0), _maprange(n, l, a2, 0.9, 0.99, 0.0, 1.0))
    l.new(wires, b.inputs["Alpha"])
    return m


def mat_plume():
    """Volume shader: density attribute of the VDB x procedural billows (noise offset animated through the 'plume_drift' Value)."""
    m, nt, n, l = _new_mat("site_plume")
    for nd in list(n):
        if nd.type != "OUTPUT_MATERIAL":
            n.remove(nd)
    out = n["Material Output"]
    pv = n.new("ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*L3.hex_lin(C.PLANT["plume"]), 1)
    pv.inputs["Anisotropy"].default_value = 0.35
    pv.inputs["Emission Color"].default_value = (*L3.hex_lin("#B8CBE6"), 1)
    em_gain = p_("plume.emission", 0.12, "faint self illumination standing for scattered sky light (per unit of billowed density)")
    att = n.new("ShaderNodeAttribute")
    att.attribute_name = "density"
    tc = n.new("ShaderNodeTexCoord")
    drift = n.new("ShaderNodeValue")
    drift.name = drift.label = "plume_drift"
    drift.outputs[0].default_value = 0.0
    gain = n.new("ShaderNodeValue")
    gain.name = gain.label = "plume_gain"
    gain.outputs[0].default_value = p_("plume.density_gain", 0.2, "volume density (1/m) where the normalized grid density is 1")
    cz = n.new("ShaderNodeCombineXYZ")
    wind = ang(float(PL("ambient.wind_toward_deg")))
    for i, wv in enumerate((wind.x, wind.y, 0.35)):
        l.new(_math(n, l, "MULTIPLY", drift.outputs[0], -wv * 40.0), cz.inputs[i])
    mp1 = _mapping(n, l, tc.outputs["Object"])
    l.new(cz.outputs[0], mp1.inputs["Location"])
    n1 = _noise(n, l, None, 0.075, 6.0, 0.62, mapping=mp1)
    mp2 = _mapping(n, l, tc.outputs["Object"])
    l.new(cz.outputs[0], mp2.inputs["Location"])
    n2 = _noise(n, l, None, 0.35, 4.0, 0.55, mapping=mp2)
    nn = _math(n, l, "ADD", _math(n, l, "MULTIPLY", n1.outputs["Fac"], 0.72), _math(n, l, "MULTIPLY", n2.outputs["Fac"], 0.28))
    shaped = _maprange(n, l, nn, 0.40, 0.68, 0.0, 2.1)
    dens = _math(n, l, "MULTIPLY", _math(n, l, "POWER", att.outputs["Fac"], 1.15), shaped)
    l.new(_math(n, l, "MULTIPLY", _math(n, l, "MULTIPLY", dens, 1.0), em_gain), pv.inputs["Emission Strength"])
    dens = _math(n, l, "MULTIPLY", dens, gain.outputs[0])
    l.new(dens, pv.inputs["Density"])
    l.new(pv.outputs["Volume"], out.inputs["Volume"])
    return m


def mat_distant():
    """Far hills: dark blue-green fading to the horizon color with the camera distance."""
    m, nt, n, l = _new_mat("site_distant")
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = 1.0
    cd = n.new("ShaderNodeCameraData")
    f = _maprange(n, l, cd.outputs["View Distance"], 900.0, 3600.0, 0.0, 0.85)
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    _mix_in(mix, "A").default_value = (*L3.hex_lin("#101A18"), 1)
    _mix_in(mix, "B").default_value = (*[c * 1.15 for c in L3.hex_lin(C.PLANT["sky"]["horizon"])], 1)
    l.new(f, mix.inputs["Factor"])
    l.new(mix.outputs["Result"], b.inputs["Base Color"])
    return m


def site_materials():
    mats = C.materials()
    ex = C.PLANT["exterior"]
    mats["tower"] = mat_tower_concrete()
    mats["grass"] = mat_ground("site_grass", "#2C3A2E", "#3A4830", 0.02, 22.0, 0.97, 0.35, fields=True)
    mats["gravel"] = mat_ground("site_gravel", "#4A4D4F", "#62666A", 0.05, 11.0, 0.9, 0.6, stones=True)
    mats["earth"] = mat_ground("site_earth", "#1A1511", "#2A2119", 0.08, 6.0, 0.98, 0.5)
    mats["asphalt"] = mat_road("site_asphalt", "#2C323A")
    mats["asphalt_dark"] = mat_road("site_asphalt_dark", "#14191F", 0.55)
    mats["paint_line"] = L3.principled("site_paint_line", ex["road_line"], 0.0, 0.7)
    mats["paint_yellow"] = L3.principled("site_paint_yellow", "#8A7A2E", 0.0, 0.7)
    mats["basin_water"] = mat_basin_water()
    mats["fill"] = mat_fill("site_fill", "#171B1E", 0.45)
    mats["elim"] = mat_fill("site_elim", "#7C858B", 0.5)
    mats["pipe_paint"] = L3.principled("site_pipe_paint", "#46525A", 0.35, 0.45)
    mats["pipe_buried"] = L3.principled("site_pipe_buried", "#5A5F5C", 0.1, 0.7)
    mats["nozzle"] = L3.principled("site_nozzle", "#30363B", 0.6, 0.4)
    mats["steel_galv"] = L3.principled("site_galv", "#8B9399", 0.85, 0.5)
    mats["ceramic"] = L3.principled("site_ceramic", "#5B3B2B", 0.0, 0.18)
    mats["transformer"] = L3.principled("site_transformer", "#566067", 0.5, 0.5)
    mats["wire"] = L3.principled("site_wire", "#1A1D21", 0.6, 0.5)
    mats["fence_post"] = L3.principled("site_fence_post", "#5C6268", 0.8, 0.45)
    mats["fence_mesh"] = mat_fence_mesh()
    mats["rain"] = mat_alpha("site_rain", "#CFE3F2", 0.22, 0.2)
    mats["spray"] = mat_alpha("site_spray", "#E6F0F8", 0.06, 0.3)
    mats["foam"] = mat_alpha("site_foam", "#D8E4EA", 0.35, 0.6)
    mats["film"] = mat_water_film()
    mats["droplet"] = mat_droplet()
    mats["plume"] = mat_plume()
    mats["lamp"] = C.emission("site_lamp", "#FFC48A", 25.0)
    mats["lamp_cool"] = C.emission("site_lamp_cool", "#D6E4FF", 18.0)
    mats["aviation"] = C.emission("site_aviation", ex["aviation_light"], 60.0)
    mats["distant"] = mat_distant()
    mats["tower_in"] = mats["concrete_tower"]
    return mats


# ---------------------------------------------------------------------------
# World and lights (blue hour)
# ---------------------------------------------------------------------------
def setup_world_exterior(sc, sun_strength=None, world_strength=None):
    """Blue-hour world of the palette (plant.sky, plant.sun): gradient sky, warm glow toward the sun, low warm sun lamp."""
    sky, sun = C.PLANT["sky"], C.PLANT["sun"]
    sun_strength = p_("world.sun_strength", 1.25, "sun lamp strength (W/m2)") if sun_strength is None else sun_strength
    world_strength = p_("world.strength", 3.0, "sky emission multiplier") if world_strength is None else world_strength
    w = bpy.data.worlds.new("site_world")
    w.use_nodes = True
    n, l = w.node_tree.nodes, w.node_tree.links
    for nd in list(n):
        if nd.type != "OUTPUT_WORLD":
            n.remove(nd)
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(tc.outputs["Generated"], sep.inputs[0])
    f = _maprange(n, l, sep.outputs["Z"], -1.0, 1.0, 0.0, 1.0)
    hz, ze = L3.hex_lin(sky["horizon"]), L3.hex_lin(sky["zenith"])
    ramp = _ramp(n, l, f, [(0.0, tuple(c * 0.35 for c in ze)), (0.43, tuple(c * 0.7 for c in hz)), (0.505, hz),
                           (0.56, tuple(0.55 * a + 0.45 * b for a, b in zip(hz, ze))), (0.75, ze), (1.0, ze)])
    ramp.color_ramp.interpolation = "EASE"
    sd = ang(sun["azimuth_deg"])
    el = math.radians(sun["elevation_deg"])
    sdir = Vector((sd.x * math.cos(el), sd.y * math.cos(el), math.sin(el)))
    dot = n.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = sdir
    l.new(tc.outputs["Generated"], dot.inputs[0])
    glow = _math(n, l, "POWER", _math(n, l, "MAXIMUM", dot.outputs["Value"], 0.0), 5.0)
    band = _maprange(n, l, sep.outputs["Z"], 0.0, 0.5, 1.0, 0.0)
    below = _maprange(n, l, sep.outputs["Z"], -0.25, 0.0, 0.0, 1.0)
    g = _math(n, l, "MULTIPLY", _math(n, l, "MULTIPLY", glow, band), below)
    glow_col = n.new("ShaderNodeMix")
    glow_col.data_type = "RGBA"
    glow_col.blend_type = "ADD"
    l.new(g, glow_col.inputs["Factor"])
    l.new(ramp.outputs["Color"], _mix_in(glow_col, "A"))
    _mix_in(glow_col, "B").default_value = (*[c * 0.35 for c in L3.hex_lin(sky["sun_glow"])], 1)
    bg = n.new("ShaderNodeBackground")  # what the camera sees
    bg.inputs["Strength"].default_value = world_strength
    l.new(glow_col.outputs["Result"], bg.inputs["Color"])
    bg_l = n.new("ShaderNodeBackground")  # what lights the scene: soft ambient, stronger than the visible sky
    bg_l.inputs["Strength"].default_value = p_("world.ambient_strength", 30.0, "sky light on the scene (the visible sky uses world.strength)")
    l.new(ramp.outputs["Color"], bg_l.inputs["Color"])
    lp = n.new("ShaderNodeLightPath")
    mix = n.new("ShaderNodeMixShader")
    l.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    l.new(bg_l.outputs["Background"], mix.inputs[1])
    l.new(bg.outputs["Background"], mix.inputs[2])
    l.new(mix.outputs["Shader"], n["World Output"].inputs["Surface"])
    sc.world = w
    for ob in [o for o in bpy.data.objects if o.type == "LIGHT" and o.name.startswith("site_sun")]:
        bpy.data.objects.remove(ob)
    ld = bpy.data.lights.new("site_sun", "SUN")
    ld.energy = sun_strength
    ld.color = L3.hex_lin(sun["color"])
    ld.angle = math.radians(2.5)
    ob = bpy.data.objects.new("site_sun", ld)
    sc.collection.objects.link(ob)
    ob.rotation_euler = sdir.to_track_quat("Z", "Y").to_euler()
    return ob


# ---------------------------------------------------------------------------
# Cooling tower
# ---------------------------------------------------------------------------
class Tower:
    """Geometry of the cooling tower and what lies in it. All dimensions from plant.json (CT) at run time."""

    def __init__(self):
        self.c = tower_center()
        self.h0 = CT("air_inlet_height")
        self.H = CT("height_above_grade")
        self.r0 = CT("base_radius")
        self.cut_c = CAM_AZ
        self.cut_half = CUT_HALF
        self.fill_b = CT("fill_bottom_above_grade")
        self.fill_h = CT("fill_height")
        self.fill_top = self.fill_b + self.fill_h
        self.spray_h = CT("spray_above_grade")
        self.elim_h = CT("drift_eliminator_above_grade")
        self.basin_r = CT("basin_radius")
        self.basin_d = CT("basin_depth")
        self.water_z = GRADE - 0.45
        self.floor_z = GRADE - self.basin_d
        self.fill_r_in = p_("tower.fill_inner_radius", 12.0, "inner radius of the fill ring (m)")
        self.fill_r_out = min(p_("tower.fill_outer_radius", 59.0, "outer radius of the fill ring (m)"), self.r0 - 2.0)
        self.col_n = int(CT("column_pairs"))
        self.main_az = MAIN0_AZ
        self.u = ang(self.main_az)
        self.v = Vector((-self.u.y, self.u.x, 0.0))
        self.lat_axis_z = zg(self.spray_h + 0.55)
        self.lat_r = p_("tower.lateral_pipe_radius", 0.2, "spray lateral pipe radius (m)")
        self.nozzle_pitch = p_("tower.nozzle_pitch", 1.6, "nozzle spacing on a lateral (m)")
        self.lat_pitch = p_("tower.lateral_pitch", 3.0, "lateral spacing along a main (m)")
        self.nozzle_d = p_("tower.rep_nozzle_distance", 37.0, "radial distance of the representative lateral (m)")
        self.nozzle_s = p_("tower.rep_nozzle_offset", 1.6, "offset of the representative nozzle on its lateral (m)")
        self.riser_off = p_("tower.riser_offset", 2.6, "distance of the risers from the tower axis along the main (m)")
        self.pipe_id = float(PL("circulating_water.pipe_id"))
        self.pipe_r = self.pipe_id / 2 + 0.06

    # -- shell -------------------------------------------------------------
    def shell_profile(self, n=120):
        h0, H = self.h0, self.H
        tb, tt = CT("shell_thickness_base"), CT("shell_thickness_top")
        hs = h0 + (H - h0) * (0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, n)))
        prof = []
        ring_h = p_("tower.top_ring_height", 2.4, "stiffening ring height at the shell top (m)")
        ring_t = p_("tower.top_ring_extra", 0.55, "extra outer thickness of the top ring (m)")
        sill = p_("tower.bottom_beam_height", 1.9, "ring beam under the shell lower edge (m)")
        prof.append((h0 - sill, tower_radius(h0), tb * 1.5 + 0.6))
        for h in hs:
            t = tt + (tb - tt) * (1 - (h - h0) / (H - h0)) ** 1.5
            if h > H - ring_h:
                t += ring_t * min(1.0, (h - (H - ring_h)) / 0.4)
            prof.append((float(h), tower_radius(h), t))
        return prof

    def shell_outer_r(self, h):
        for (hh, r, t) in self.shell_profile(60):
            if hh >= h:
                return r + t
        return self.r0

    def build_shell(self, mats):
        prof = self.shell_profile()
        res = {}
        sectors = {"removable": (self.cut_c - self.cut_half, self.cut_c + self.cut_half),
                   "kept": (self.cut_c + self.cut_half, self.cut_c - self.cut_half + 360.0)}
        for part, (a0, a1) in sectors.items():
            mb = MB()
            nseg = max(4, int(round((a1 - a0) / 1.0)))
            phis = [math.radians(a0 + (a1 - a0) * k / nseg) for k in range(nseg + 1)]
            cs = [(math.cos(p), math.sin(p)) for p in phis]
            vo, vi = [], []
            for (h, rin, t) in prof:
                z = zg(h)
                vo.append([mb.v((self.c.x + (rin + t) * c, self.c.y + (rin + t) * s, z)) for c, s in cs])
                vi.append([mb.v((self.c.x + rin * c, self.c.y + rin * s, z)) for c, s in cs])
            m = len(prof)
            for i in range(m - 1):
                for k in range(nseg):
                    mb.quad(vo[i][k], vo[i][k + 1], vo[i + 1][k + 1], vo[i + 1][k], "tower")
                    mb.quad(vi[i][k + 1], vi[i][k], vi[i + 1][k], vi[i + 1][k + 1], "tower_in")
            for k in range(nseg):  # top and bottom faces
                mb.quad(vo[-1][k], vi[-1][k], vi[-1][k + 1], vo[-1][k + 1], "tower")
                mb.quad(vo[0][k + 1], vi[0][k + 1], vi[0][k], vo[0][k], "tower")
            for k in (0, nseg):  # cut end faces
                for i in range(m - 1):
                    if k == 0:
                        mb.quad(vo[i][k], vo[i + 1][k], vi[i + 1][k], vi[i][k], "cut")
                    else:
                        mb.quad(vo[i + 1][k], vo[i][k], vi[i][k], vi[i + 1][k], "cut")
            ob = mb.finish(f"tower_shell_{part}", "exterior_" + part, mats)
            res[part] = ob
        return res

    # -- columns, basin ----------------------------------------------------
    def build_columns_and_basin(self, mats):
        N = self.col_n
        r_top = self.r0 + 0.6
        r_foot = r_top + p_("tower.column_foot_extra", 6.5, "foot radius minus top radius of the V columns (m)")
        z_top = zg(self.h0 - 0.9)
        d_phi = 180.0 / N
        a_lo, a_hi = self.cut_c - self.cut_half, self.cut_c + self.cut_half
        mbs = {"removable": MB(), "kept": MB()}

        def in_cut(a):
            return ((a - a_lo) % 360.0) < (a_hi - a_lo)

        col_r = p_("tower.column_radius", 0.62, "radius of the diagonal columns (m, octagonal section)")
        for i in range(N):
            phi = i * 360.0 / N
            top = self.c + ang(phi) * r_top
            top.z = z_top
            mb = mbs["removable" if in_cut(phi) else "kept"]
            for sgn in (-1, 1):
                pf = phi + sgn * d_phi
                foot = self.c + ang(pf) * r_foot
                foot.z = GRADE
                mb.cyl(foot, top, col_r, col_r, sides=8, mat="tower")
        for i in range(N):  # footings at the shared feet
            pf = (i + 0.5) * 360.0 / N
            foot = self.c + ang(pf) * r_foot
            mb = mbs["removable" if in_cut(pf) else "kept"]
            mb.box(foot + V(0, 0, 0.35), (2.6, 2.6, 0.7), rot=pf, mat="concrete")
        return {k: mb.finish(f"tower_columns_{k}", "exterior_" + k, self._mats) for k, mb in mbs.items()}

    def build_basin(self, mats):
        """Basin: floor, wall ring, water surface, apron around the tower."""
        mb = MB()
        R, Rw = self.basin_r, self.basin_r + 1.3
        seg = 180
        zf, zt = self.floor_z - 0.6, GRADE + 0.55
        ring = [(R, self.floor_z), (R, zt), (Rw, zt), (Rw, zf), (0.0, zf)]
        # wall: inner face, top, outer face, bottom
        rows = []
        for (r, z) in [(0.0, self.floor_z), (R, self.floor_z), (R, zt), (Rw, zt), (Rw, zf)]:
            rows.append([mb.v((self.c.x + r * math.cos(2 * math.pi * k / seg), self.c.y + r * math.sin(2 * math.pi * k / seg), z))
                         for k in range(seg)])
        for i in range(4):
            for k in range(seg):
                k2 = (k + 1) % seg
                if i == 0:
                    mb.quad(rows[i][k], rows[i][k2], rows[i + 1][k2], rows[i + 1][k], "concrete")
                else:
                    mb.quad(rows[i][k], rows[i][k2], rows[i + 1][k2], rows[i + 1][k], "concrete")
        ob = mb.finish("tower_basin_concrete", "exterior_kept", self._mats)
        # water surface
        mw = MB()
        ctr = mw.v((self.c.x, self.c.y, self.water_z))
        rr = [mw.v((self.c.x + R * math.cos(2 * math.pi * k / seg), self.c.y + R * math.sin(2 * math.pi * k / seg), self.water_z))
              for k in range(seg)]
        for k in range(seg):
            mw.tri(ctr, rr[k], rr[(k + 1) % seg], "basin_water")
        water = mw.finish("tower_basin_water", "interior", self._mats, smooth=False)
        # paved apron around the basin
        ma = MB()
        Ra = Rw + p_("tower.apron_width", 14.0, "paved apron width around the basin (m)")
        r_in = [ma.v((self.c.x + Rw * math.cos(2 * math.pi * k / seg), self.c.y + Rw * math.sin(2 * math.pi * k / seg), GRADE + 0.04)) for k in range(seg)]
        r_out = [ma.v((self.c.x + Ra * math.cos(2 * math.pi * k / seg), self.c.y + Ra * math.sin(2 * math.pi * k / seg), GRADE + 0.04)) for k in range(seg)]
        for k in range(seg):
            ma.quad(r_in[k], r_out[k], r_out[(k + 1) % seg], r_in[(k + 1) % seg], "gravel")
        apron = ma.finish("tower_apron", "exterior_kept", self._mats, smooth=False)
        return [ob, water, apron]

    def build(self, mats):
        self._mats = mats
        out = {}
        out["shell"] = self.build_shell(mats)
        out["columns"] = self.build_columns_and_basin(mats)
        out["basin"] = self.build_basin(mats)
        return out


def tri_wave(x):
    """Triangle wave in [-1, 1] with period 1."""
    return 2.0 * np.abs(2.0 * (x - np.floor(x + 0.5))) - 1.0


def smooth_poly(pts, bend_r, step=0.5):
    out, _ = L3.fillet_polyline([Vector(p) for p in pts], bend_r, step)
    return out


class TowerInterior(Tower):
    """Interior of the tower: supports, fill, sprays, eliminators, risers and mains, rain zone, insert at m3_evaporation."""

    SHEET_PITCH = p_("fill.sheet_pitch", 0.026, "distance between two film fill sheets (m)")
    SHEET_T = p_("fill.sheet_thickness", 0.0012, "fill sheet thickness (m)")
    CORR_A = p_("fill.corrugation_amplitude", 0.006, "half amplitude of the sheet corrugation (m)")
    CORR_L = p_("fill.corrugation_pitch", 0.034, "corrugation pitch along the flutes (m)")
    CORR_ALPHA = math.radians(p_("fill.corrugation_angle_deg", 35.0, "flute angle from the vertical (deg)"))
    FILM_OFF = 0.0018

    def plan_points(self):
        """Key points of the water path in the tower (nozzle, landing point, insert frame)."""
        c, u, v = self.c, self.u, self.v
        self.R_f = c + u * self.riser_off
        self.R_o = c - u * self.riser_off
        self.J = c + u * self.nozzle_d
        self.N = self.J + v * self.nozzle_s
        L0 = self.N + u * 0.55
        d = L0 - c
        self.r_L = d.length
        self.phi_L = math.degrees(math.atan2(d.y, d.x))
        self.e_r = ang(self.phi_L)
        self.e_t = Vector((-self.e_r.y, self.e_r.x, 0.0))
        self.L = c + self.e_r * self.r_L
        self.z_e = zg(self.fill_b + p_("fill.evaporation_height_fraction", 0.55, "m3_evaporation height in the fill (fraction of its height)") * self.fill_h)
        self.z_fill_top = zg(self.fill_top)
        self.z_fill_bot = zg(self.fill_b)
        self.z_nozzle = zg(self.spray_h)
        cwz = PL("site.connections.cw_return_exit")[2]
        self.z_deep = min(cwz, GRADE - (self.basin_d + 0.6 + self.pipe_r + 0.4))
        self.slope_x0 = c.x - self.basin_r - 100.0
        self.slope_x1 = c.x - self.basin_r - 12.0

    def W(self, u, v, z):
        p = self.L + self.e_r * u + self.e_t * v
        return Vector((p.x, p.y, z))

    # -- sheet surface -------------------------------------------------------
    def sheet_v(self, k, k_t, u, z):
        s = 1.0 if (k % 2 == 0) else -1.0
        ph = (z * math.cos(self.CORR_ALPHA) + s * u * math.sin(self.CORR_ALPHA)) / self.CORR_L
        arr = np.sin(2 * np.pi * np.asarray(ph)) * 0.8 + np.sin(6 * np.pi * np.asarray(ph)) * 0.08
        return (k - k_t) * self.SHEET_PITCH + self.CORR_A * arr

    def film_line(self, z0, z1, n=None):
        """Centerline of the water film on the target sheet, from z0 down to z1 (flow direction)."""
        n = n or max(2, int(abs(z0 - z1) / 0.004))
        zs = np.linspace(z0, z1, n)
        vs = self.sheet_v(self.k_t, self.k_t, 0.0, zs) - self.FILM_OFF
        return [self.W(0.0, float(v), float(z)) for v, z in zip(vs, zs)]

    # -- build ---------------------------------------------------------------
    def build_interior(self, mats):
        self._mats = mats
        self.plan_points()
        res = {}
        c = self.c
        # --- supports below the fill --------------------------------------
        mb = MB()
        z_beam_top = self.z_fill_bot
        nrad = 36
        r_list = np.arange(self.fill_r_in - 1.0, self.fill_r_out + 3.0, 7.0)
        for r in r_list:
            for i in range(nrad):
                a = 360.0 * i / nrad
                p = c + ang(a) * r
                zc = (self.floor_z + z_beam_top - 0.9) / 2
                mb.box((p.x, p.y, zc), (0.6, 0.6, z_beam_top - 0.9 - self.floor_z), rot=a, mat="concrete", caps=(False, True))
                a2 = a + 360.0 / nrad
                q = c + ang(a2) * r
                mid = (p + q) / 2
                ln = (q - p).length
                mb.box((mid.x, mid.y, z_beam_top - 0.45), (ln, 0.5, 0.9), rot=a + 180.0 / nrad + 90.0, mat="concrete")
        for i in range(nrad):
            a = 360.0 * i / nrad
            p0 = c + ang(a) * (r_list[0])
            p1 = c + ang(a) * (r_list[-1])
            mid = (p0 + p1) / 2
            mb.box((mid.x, mid.y, z_beam_top - 0.45), ((p1 - p0).length, 0.5, 0.9), rot=a, mat="concrete")
        res["supports"] = mb.finish("tower_supports", "interior", mats, smooth=False)

        # --- fill modules and insert --------------------------------------
        res.update(self.build_fill(mats))
        # --- distribution --------------------------------------------------
        res.update(self.build_distribution(mats))
        # --- eliminators ---------------------------------------------------
        res["eliminators"] = self.build_eliminators(mats)
        # --- rain, foam, lights ---------------------------------------------
        res.update(self.build_rain(mats))
        res["lights"] = self.build_lights(mats)
        return res

    def build_fill(self, mats):
        w = p_("fill.module_depth", 1.2, "radial depth of a fill module (m)")
        wt = p_("fill.module_width", 1.0, "tangential width of a fill module (m)")
        gap = 0.03
        mb_main, mb_near = MB(), MB()
        h = self.fill_h
        zc = (self.z_fill_bot + self.z_fill_top) / 2
        m_min = -int((self.r_L - w / 2 - self.fill_r_in) // w)
        m_max = int((self.fill_r_out - w / 2 - self.r_L) // w)
        self.insert_info = None
        for m in range(m_min, m_max + 1):
            r = self.r_L + m * w
            n = max(8, int(round(2 * math.pi * r / wt)))
            wid = 2 * math.pi * r / n
            off = 0.0 if m % 2 == 0 else 0.5
            for i in range(n):
                phi = self.phi_L + (i + off) * 360.0 / n
                p = c = self.c + ang(phi) * r
                if m == 0 and i == 0:
                    self.insert_info = (w - gap, wid - gap)
                    continue
                d = (p - self.L).length
                mb = mb_near if d < 2.7 else mb_main
                mb.box((p.x, p.y, zc), (w - gap, wid - gap, h), rot=phi, mat="fill")
        out = {"fill": mb_main.finish("tower_fill_modules", "interior", mats, smooth=False),
               "fill_near": mb_near.finish("tower_fill_insert_neighbors", "interior", mats, smooth=False)}
        out.update(self.build_insert(mats))
        return out

    def grid_object(self, name, part, mats, mat_name, us, zs, vfun, cell_ok=None, v_shift=0.0):
        """Surface v(u, z) of one sheet as a grid mesh (numpy, fast). cell_ok(u_mid, z_mid) -> bool array removes cells."""
        UU, ZZ = np.meshgrid(us, zs, indexing="ij")
        VV = vfun(UU, ZZ) + v_shift
        P = self.L
        X = P.x + self.e_r.x * UU + self.e_t.x * VV
        Y = P.y + self.e_r.y * UU + self.e_t.y * VV
        verts = np.stack([X.ravel(), Y.ravel(), ZZ.ravel()], axis=1)
        nu, nz = len(us), len(zs)
        ii, jj = np.meshgrid(np.arange(nu - 1), np.arange(nz - 1), indexing="ij")
        if cell_ok is not None:
            um = (us[:-1] + us[1:]) / 2
            zm = (zs[:-1] + zs[1:]) / 2
            UM, ZM = np.meshgrid(um, zm, indexing="ij")
            keep = cell_ok(UM, ZM)
            ii, jj = ii[keep], jj[keep]
        else:
            ii, jj = ii.ravel(), jj.ravel()
        idx = lambda a, b: a * nz + b
        faces = np.stack([idx(ii, jj), idx(ii + 1, jj), idx(ii + 1, jj + 1), idx(ii, jj + 1)], axis=1)
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts.tolist(), [], faces.tolist())
        me.update()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(mats[mat_name])
        ob = bpy.data.objects.new(name, me)
        coll(MODULE, part).objects.link(ob)
        return ob

    def build_insert(self, mats):
        """Real-size fill module at m3_evaporation: corrugated sheets, water film, droplets. Collection site_detail."""
        depth, width = self.insert_info
        pitch = self.SHEET_PITCH
        K = int(round(width / pitch))
        self.k_t = K // 2
        z0, z1 = self.z_fill_bot, self.z_fill_top
        rng = np.random.default_rng(7)
        n_fine = (self.k_t, self.k_t + 2)
        win = p_("fill.pocket_half_height", 0.42, "half height of the view slot cut in front of the target sheet (m)")
        fine_u = p_("fill.fine_half_width", 0.42, "half width of the finely meshed window of a sheet (m)")
        fine_z = p_("fill.fine_half_height", 0.30, "half height of the finely meshed window of a sheet (m)")
        d_fine = p_("fill.fine_step", 0.0022, "grid step in the fine window (m)")
        d_coarse = 0.02

        def axis(lo, hi, c, half):
            a = [np.arange(lo, c - half, d_coarse), np.arange(c - half, c + half, d_fine), np.arange(c + half, hi + d_coarse, d_coarse)]
            ax = np.unique(np.concatenate(a + [np.array([hi])]))
            return ax[(ax >= lo - 1e-9) & (ax <= hi + 1e-9)]

        us = axis(-depth / 2, depth / 2, 0.0, fine_u)
        zs = axis(z0, z1, self.z_e, fine_z)
        sheets = []
        mb = MB()
        for k in range(K):
            fine = n_fine[0] <= k <= n_fine[1]
            in_slot = k < self.k_t
            if not fine:
                if in_slot:
                    for (za, zb) in ((z0, self.z_e - win), (self.z_e + win, z1)):
                        self._plate(mb, k, depth, za, zb)
                else:
                    self._plate(mb, k, depth, z0, z1)
                continue
            ok = (lambda um, zm: np.abs(zm - self.z_e) >= win) if in_slot else None
            ob = self.grid_object(f"fill_insert_sheet_{k:02d}", "detail", mats, "fill", us, zs,
                                  lambda U, Z, k=k: self.sheet_v(k, self.k_t, U, Z), ok)
            sheets.append(ob)
            if k == self.k_t:
                film = self.grid_object("fill_insert_film", "detail", mats, "film", us, zs,
                                        lambda U, Z, k=k: self.sheet_v(k, self.k_t, U, Z), None, v_shift=-self.FILM_OFF)
        plates = mb.finish("fill_insert_plates", "detail", mats, smooth=False)
        for ob in sheets + [plates]:
            sol = ob.modifiers.new("thickness", "SOLIDIFY")
            sol.thickness = self.SHEET_T
            sol.offset = 0.0
        # droplets on the film and hanging drops between the sheets
        md = MB()
        for _ in range(40):
            u = rng.uniform(-fine_u * 0.9, fine_u * 0.9)
            z = rng.uniform(self.z_e - fine_z * 0.9, self.z_e + fine_z * 0.9)
            r = float(rng.uniform(0.002, 0.005))
            v = float(self.sheet_v(self.k_t, self.k_t, u, z)) - self.FILM_OFF - r * 0.55
            self._sphere(md, self.W(u, v, z), r, (1.0, 1.0, 1.35))
        for _ in range(8):
            u = rng.uniform(-fine_u * 0.8, fine_u * 0.8)
            z = rng.uniform(self.z_e - fine_z * 0.9, self.z_e + fine_z * 0.9)
            r = float(rng.uniform(0.0015, 0.0025))
            v = float(pitch * 0.5)
            self._sphere(md, self.W(u, v, z), r, (1.0, 1.0, 1.3))
        drops = md.finish("fill_insert_drops", "detail", mats)
        return {"insert_sheets": sheets, "insert_film": film, "insert_drops": drops}

    def _plate(self, mb, k, depth, za, zb):
        v = (k - self.k_t) * self.SHEET_PITCH
        a = [mb.v(self.W(-depth / 2, v, za)), mb.v(self.W(depth / 2, v, za)),
             mb.v(self.W(depth / 2, v, zb)), mb.v(self.W(-depth / 2, v, zb))]
        mb.quad(*a, "fill")

    def _sphere(self, mb, p, r, squash=(1, 1, 1)):
        bm = mb.bm
        n0 = len(bm.verts)
        res = bmesh.ops.create_icosphere(bm, subdivisions=4, radius=r)
        mi = mb.mi("droplet")
        tv = res["verts"]
        # orient the squash along the sheet frame: e_r, e_t, z
        for vv in tv:
            x, y, z = vv.co
            vv.co = Vector((p.x + (self.e_r.x * x + self.e_t.x * y) * squash[0], p.y + (self.e_r.y * x + self.e_t.y * y) * squash[1],
                            p.z + z * squash[2]))
        for f in bm.faces:
            if all(vv in tv for vv in f.verts):
                f.material_index = mi

    def distribution_chain(self):
        """Polylines (lists of Vectors) of the water path from the buried pipe to the fill."""
        c, u = self.c, self.u
        zd = self.z_deep
        yf = self.R_f.y
        ret_pts = [V(*PL("site.connections.cw_return_exit")), V(PL("site.connections.cw_return_exit")[0], yf, PL("site.connections.cw_return_exit")[2]),
                   V(self.slope_x0, yf, PL("site.connections.cw_return_exit")[2]), V(self.slope_x1, yf, zd),
                   V(self.R_f.x, yf, zd), V(self.R_f.x, self.R_f.y, GRADE)]
        ret = smooth_poly(ret_pts, 12.0, 0.5)
        riser = smooth_poly([ret_pts[-1], V(self.R_f.x, self.R_f.y, self.lat_axis_z),
                             V(*(c + u * (self.riser_off + 10.0)).to_tuple()[:2], self.lat_axis_z)], 3.4, 0.3)
        M1 = riser[-1]
        dist = smooth_poly([M1, V(self.J.x, self.J.y, self.lat_axis_z), V(self.N.x, self.N.y, self.lat_axis_z)], 0.6, 0.1)
        N_in = dist[-1]
        N_tip = V(self.N.x, self.N.y, self.z_nozzle)
        # ballistic drop from the nozzle tip to the landing point on the fill top
        fall = self.z_nozzle - self.z_fill_top
        tf = math.sqrt(2 * fall / 9.81)
        drop = []
        for t in np.linspace(0.0, tf, 14):
            f = t / tf
            drop.append(V(self.N.x + (self.L.x - self.N.x) * f, self.N.y + (self.L.y - self.N.y) * f, self.z_nozzle - 0.5 * 9.81 * t * t))
        drop[-1] = V(self.L.x, self.L.y, self.z_fill_top)
        spray = [N_in, N_tip] + drop[1:]
        film = self.film_line(self.z_fill_top, self.z_e)
        film[0] = V(self.L.x, self.L.y, self.z_fill_top)
        film[0] = drop[-1]
        return {"cw_return_pipe": ret, "tower_riser": riser, "tower_distribution": dist, "tower_spray": spray, "tower_fill": film}

    def build_distribution(self, mats):
        c = self.c
        mb = MB()
        zax = self.lat_axis_z
        chain = self.distribution_chain()
        # buried return line and risers
        r_mb = MB()
        r_mb.tube(chain["cw_return_pipe"], self.pipe_r, 20, "pipe_buried")
        r_mb.tube(chain["tower_riser"], self.pipe_r, 20, "pipe_paint")
        # second line of the pair (mirrored along the main axis)
        self.second_line = self.build_second_riser(r_mb)
        res = {"risers": r_mb.finish("tower_risers", "interior", mats)}
        # hub, mains, laterals, nozzles
        R = self.fill_r_out - 0.5
        r_main0 = self.pipe_r
        mb.cyl((c.x, c.y, zax - 1.5), (c.x, c.y, zax + 1.5), r_main0 + 0.5, sides=24, mat="pipe_paint")
        nozzle_mb = MB()
        spray_mb = MB()
        rng = np.random.default_rng(3)
        rep_nozzle_done = False
        for k in range(4):
            az = self.main_az + 90.0 * k
            a = ang(az)
            b = Vector((-a.y, a.x, 0.0))
            n_seg = 8
            for j in range(n_seg):
                d0, d1 = R * j / n_seg, R * (j + 1) / n_seg
                rr0 = max(0.32, r_main0 * (1 - 0.8 * d0 / R) ** 1.0)
                rr1 = max(0.32, r_main0 * (1 - 0.8 * d1 / R) ** 1.0)
                mb.cyl(c + a * d0 + V(0, 0, zax), c + a * d1 + V(0, 0, zax), rr0, rr1, sides=16, mat="pipe_paint", caps=False)
            d = self.lat_pitch + 2.5
            while d < R - 0.5:
                half = min(0.9 * d, math.sqrt(max(R * R - d * d, 0.0)))
                for sg in (-1, 1):
                    p_in = c + a * d
                    p_out = p_in + b * (sg * half)
                    mb.cyl(p_in + V(0, 0, zax), p_out + V(0, 0, zax), self.lat_r, self.lat_r * 0.8, sides=8, mat="pipe_paint")
                    s = self.nozzle_pitch * 0.5 if k != 0 else self.nozzle_s
                    s = self.nozzle_s if (k == 0 and abs(d - self.nozzle_d) < 0.01) else self.nozzle_pitch * 0.5
                    while s < half - 0.2:
                        q = p_in + b * (sg * s)
                        nozzle_mb.cyl(V(q.x, q.y, zax - self.lat_r), V(q.x, q.y, self.z_nozzle + 0.12), 0.05, 0.05, sides=6, mat="nozzle", caps=False)
                        nozzle_mb.cyl(V(q.x, q.y, self.z_nozzle + 0.12), V(q.x, q.y, self.z_nozzle), 0.07, 0.11, sides=8, mat="nozzle")
                        spray_mb.cyl(V(q.x, q.y, self.z_nozzle), V(q.x, q.y, self.z_fill_top + 0.15), 0.03, 0.55, sides=8, mat="spray", caps=False)
                        s += self.nozzle_pitch
                d += self.lat_pitch
            if k == 0:  # spray cones and drops are only drawn where nozzles exist
                pass
        res["mains"] = mb.finish("tower_mains_laterals", "interior", mats)
        res["nozzles"] = nozzle_mb.finish("tower_nozzles", "interior", mats)
        res["spray_cones"] = spray_mb.finish("tower_spray_cones", "interior", mats, smooth=False)
        return res

    def build_second_riser(self, mb):
        """Second circulating water line of the pair (feeds the opposite main): simplified, same depth."""
        exit_p = PL("site.connections.cw_return_exit")
        dx = -p_("pipes.line_gap", 12.0, "spacing between the two lines of a pair (m)")
        yo = self.R_o.y
        pts = [V(exit_p[0] + dx, exit_p[1], exit_p[2]), V(exit_p[0] + dx, yo, exit_p[2]), V(self.slope_x0, yo, exit_p[2]),
               V(self.slope_x1, yo, self.z_deep), V(self.R_o.x, yo, self.z_deep), V(self.R_o.x, self.R_o.y, GRADE)]
        ret = smooth_poly(pts, 12.0, 0.5)
        mb.tube(ret, self.pipe_r, 20, "pipe_buried")
        up = smooth_poly([pts[-1], V(self.R_o.x, self.R_o.y, self.lat_axis_z),
                          V(*(self.c - self.u * (self.riser_off + 10.0)).to_tuple()[:2], self.lat_axis_z)], 3.4, 0.3)
        mb.tube(up, self.pipe_r, 20, "pipe_paint")
        return ret

    def build_eliminators(self, mats):
        mb = MB()
        mb_cut = MB()  # modules in the cut sector: lifted with the shell so the reveal shows the stack below
        w, wt = 2.4, 1.5
        zc = zg(self.elim_h) + 0.25
        r = self.fill_r_in + w / 2
        while r + w / 2 <= self.fill_r_out + 0.01:
            n = max(8, int(round(2 * math.pi * r / wt)))
            for i in range(n):
                phi = 360.0 * (i + 0.5 * (int(r) % 2)) / n
                p = self.c + ang(phi) * r
                # skip near the mains
                rel = math.radians(phi - self.main_az)
                dm = abs(r * math.sin(((rel + math.pi / 4) % (math.pi / 2)) - math.pi / 4))
                if dm < 1.9:
                    continue
                in_cut = abs((phi - self.cut_c + 180.0) % 360.0 - 180.0) < self.cut_half
                (mb_cut if in_cut else mb).box((p.x, p.y, zc), (w - 0.04, 2 * math.pi * r / n - 0.04, 0.5), rot=phi, mat="elim")
            r += w
        mb_cut.finish("tower_eliminators_cut", "exterior_removable", mats, smooth=False)
        return mb.finish("tower_eliminators", "interior", mats, smooth=False)

    def build_rain(self, mats):
        rng = np.random.default_rng(11)
        n = int(p_("rain.count", 14000, "number of rain streaks"))
        mb = MB()
        for _ in range(n):
            r = math.sqrt(rng.uniform(self.fill_r_in ** 2, (self.fill_r_out - 0.5) ** 2))
            a = rng.uniform(0, 2 * math.pi)
            ln = rng.uniform(1.2, 3.8)
            zt = rng.uniform(self.water_z + ln, self.z_fill_bot - 0.05)
            x, y = self.c.x + r * math.cos(a), self.c.y + r * math.sin(a)
            wd = 0.012
            for ca, sa in ((1, 0), (0, 1)):
                v = [mb.v((x - ca * wd, y - sa * wd, zt)), mb.v((x + ca * wd, y + sa * wd, zt)),
                     mb.v((x + ca * wd, y + sa * wd, zt - ln)), mb.v((x - ca * wd, y - sa * wd, zt - ln))]
                mb.quad(*v, "rain")
        rain = mb.finish("tower_rain", "interior", mats, smooth=False)
        # foam patches on the basin
        mf = MB()
        for _ in range(4500):
            r = math.sqrt(rng.uniform(self.fill_r_in ** 2, (self.fill_r_out) ** 2))
            a = rng.uniform(0, 2 * math.pi)
            s = rng.uniform(0.25, 0.8)
            th = rng.uniform(0, math.pi)
            x, y = self.c.x + r * math.cos(a), self.c.y + r * math.sin(a)
            z = self.water_z + 0.025
            v = [mf.v((x + s * math.cos(th + q) * 0.7, y + s * math.sin(th + q) * 0.7, z)) for q in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]
            mf.quad(*v, "foam")
        foam = mf.finish("tower_foam", "interior", mats, smooth=False)
        return {"rain": rain, "foam": foam}

    def build_lights(self, mats):
        mb = MB()
        zt = zg(self.H - 1.3)
        ro = self.shell_outer_r(self.H - 1.3) + 0.25
        for k in range(4):
            p = self.c + ang(45.0 + 90.0 * k) * ro
            self._sphere(mb, V(p.x, p.y, zt), 0.55)
        for k in range(4):
            mb.mi("aviation")
        for f in mb.bm.faces:
            f.material_index = mb.mi("aviation")
        ob = mb.finish("tower_aviation_lights", "exterior_kept", mats, smooth=True)
        for k in range(4):
            p = self.c + ang(45.0 + 90.0 * k) * (ro + 1.5)
            ld = bpy.data.lights.new(f"avi_{k}", "POINT")
            ld.energy = 3000
            ld.color = L3.hex_lin(C.PLANT["exterior"]["aviation_light"])
            ld.shadow_soft_size = 0.5
            lo = bpy.data.objects.new(f"avi_{k}", ld)
            lo.location = (p.x, p.y, zt)
            coll(MODULE, "exterior_kept").objects.link(lo)
        return ob


# ---------------------------------------------------------------------------
# Cameras, placeholders, runner
# ---------------------------------------------------------------------------
def make_camera(name, loc, target, lens, shift_y=0.0, sensor_fit="AUTO", clip=(0.3, 6000.0)):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start, cd.clip_end = clip
    cd.shift_y = shift_y
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = Vector(loc)
    L3.look_at(ob, target)
    bpy.context.scene.camera = ob
    return ob


def clean_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)


def build(mats=None):
    """Add the site to the current scene. Returns {"paths": {...}, "points": {...}}."""
    mats = mats or site_materials()
    T = TowerInterior()
    circ = Circulating(T)
    T.build(mats)
    T.build_interior(mats)
    circ.build(mats)
    log("tower, pumphouse built")
    G = Ground(T, circ)
    G.build(mats)
    log("ground built")
    build_roads(mats, G)
    build_paths(mats, G)
    build_fence(mats)
    build_switchyard(mats)
    build_transformers(mats)
    build_lamp_posts(mats)
    build_street_lamps(mats)
    build_trees(mats)
    build_treeline(mats, T)
    log("site equipment built")
    if "--no-plume" not in C.ARGS:
        build_plume(mats, T)
    ch = T.distribution_chain()
    segs = {k: [list(p) for p in ch[k]] for k in ("cw_return_pipe", "tower_riser", "tower_distribution", "tower_spray", "tower_fill")}
    for k, v in circ.paths().items():
        segs[k] = [list(p) for p in v]
    pts = {"m3_evaporation": list(ch["tower_fill"][-1]), "tower_exit_center": [T.c.x, T.c.y, zg(T.H)],
           "cw_return_exit": list(PL("site.connections.cw_return_exit")), "cw_supply_entry": list(PL("site.connections.cw_supply_entry"))}
    return {"paths": segs, "points": pts, "tower": T, "circ": circ, "mats": mats}


def check_paths(segs, pts):
    """Contiguity of the consecutive segments (1 mm) and the connection points equal to plant.json."""
    order = ["cw_return_pipe", "tower_riser", "tower_distribution", "tower_spray", "tower_fill"]
    liquid = ["tower_rain", "tower_basin", "cw_pumps", "cw_supply_pipe"]
    for chain in (order, liquid):
        for a, b in zip(chain[:-1], chain[1:]):
            d = (Vector(segs[a][-1]) - Vector(segs[b][0])).length
            assert d < 1e-3, f"{a} -> {b} gap {d}"
    assert (Vector(segs["tower_fill"][-1]) - Vector(segs["tower_rain"][0])).length < 1e-3, "fill -> rain gap"
    assert (Vector(segs["cw_return_pipe"][0]) - Vector(pts["cw_return_exit"])).length < 1e-6
    assert (Vector(segs["cw_supply_pipe"][-1]) - Vector(pts["cw_supply_entry"])).length < 1e-6


def count_triangles():
    dg = bpy.context.evaluated_depsgraph_get()
    n = 0
    for ob in bpy.data.objects:
        if ob.type == "MESH" and not ob.name.startswith("ph_"):
            n += sum(len(p.vertices) - 2 for p in ob.evaluated_get(dg).data.polygons)
    return n


def parse_still_camera(T, circ, name):
    c = T.c
    if name == "tower_cut":
        d = ang(CAM_AZ - 14.0)
        loc = c + d * 165.0 + V(0, 0, GRADE + 55.0)
        tgt = V(c.x - 4.0, c.y, GRADE + 26.0)
        return make_camera("cam", loc, tgt, 27.0)
    if name == "plume":
        d = ang(CAM_AZ + 25.0)
        loc = c + d * 560.0 + V(0, 0, GRADE + 120.0)
        tgt = V(c.x + 90.0, c.y + 60.0, GRADE + 235.0)
        return make_camera("cam", loc, tgt, 30.0)
    if name == "aerial":
        tgt = V(215.0, 60.0, GRADE + 85.0)
        loc = tgt + ang(CAM_AZ) * 600.0 + V(0, 0, 200.0)
        return make_camera("cam", loc, tgt, 27.0)
    if name == "street":
        loc = V(P_STREET_X, -340.0, GRADE + 1.7)
        tgt = V(P_STREET_X, 1000.0, GRADE + 1.7)
        return make_camera("cam", loc, tgt, 23.0, shift_y=0.17, clip=(0.5, 8000.0))
    if name == "fill_detail":
        z = T.z_e
        loc = T.W(0.40, -0.30, z + 0.07)
        tgt = T.W(0.0, 0.0, z)
        cam = make_camera("cam", loc, tgt, 85.0, clip=(0.02, 50.0))
        return cam
    raise KeyError(name)


def add_still_lights(name, T, cam):
    """Extra lights for the stills only (the video sets its own)."""
    sc = bpy.context.scene
    if name == "fill_detail":
        tgt = T.W(0.0, 0.0, T.z_e)
        d = cam.location - tgt
        az = math.degrees(math.atan2(d.y, d.x))
        L3.light_rig(tgt, az, 0.035, cam_loc=cam.location, gain=1.8)
        for ob in bpy.data.objects:  # round softboxes: no square reflections in the droplets
            if ob.type == "LIGHT" and ob.name.split(".")[0] in ("key", "fill", "fill_cam"):
                ob.data.shape = "DISK"
                ob.data.size = max(ob.data.size, ob.data.size_y)
    if name == "tower_cut":
        tgt = V(T.c.x, T.c.y, GRADE + 12.0)
        d = ang(CAM_AZ - 18.0)
        L3.area_light("cut_fill", tgt + d * 160.0 + V(0, 0, 55.0), tgt, 90.0, p_("stills.tower_cut_fill_w", 2.5e5, "extra soft fill for the tower cut still (W)"),
                      (0.75, 0.85, 1.0), 40.0)


def set_glare_threshold(sc, thr):
    ng = sc.compositing_node_group
    if ng is None:
        return
    for nd in ng.nodes:
        if nd.bl_idname == "CompositorNodeGlare":
            try:
                nd.inputs["Threshold"].default_value = thr
            except Exception as exc:  # noqa: BLE001
                log("glare threshold:", exc)


def render_still(name, preview, res):
    sc = bpy.context.scene
    T, circ = res["tower"], res["circ"]
    C.setup_still(res=(2160, 2700), samples=64 if preview else 128, preview=preview)
    if name == "fill_detail":
        pass  # keep the studio world of the primary film look
    else:
        setup_world_exterior(sc)
        sc.cycles.volume_bounces = 3
    for cn in ("site_exterior_removable", "site_plume"):  # each still starts from the full scene
        if cn in bpy.data.collections:
            bpy.data.collections[cn].hide_render = False
    if "tower_fill_insert_neighbors" in bpy.data.objects:
        bpy.data.objects["tower_fill_insert_neighbors"].hide_render = False
    cam = parse_still_camera(T, circ, name)
    add_still_lights(name, T, cam)
    if name != "fill_detail":
        set_glare_threshold(sc, p_("stills.glare_threshold", 3.0, "compositor bloom threshold of the exterior stills"))
    if name in ("tower_cut", "fill_detail"):
        for cn in ("site_exterior_removable",):
            if cn in bpy.data.collections:
                bpy.data.collections[cn].hide_render = True
    if name == "fill_detail":
        bpy.data.objects["tower_fill_insert_neighbors"].hide_render = True
        for cn in ("site_plume",):
            if cn in bpy.data.collections:
                bpy.data.collections[cn].hide_render = True
    out = os.path.join(ROOT, "out", "stills", f"site_{name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sc.render.filepath = out
    t = time.time()
    bpy.ops.render.render(write_still=True)
    log(f"rendered {out} in {time.time() - t:.0f}s")
    # 8 bit dithered copy for reviewing (the 16 bit PNG above is the deliverable)
    sc.render.image_settings.color_depth = "8"
    sc.render.dither_intensity = 2.0
    bpy.data.images["Render Result"].save_render(filepath=out.replace(".png", "_review.png"), scene=sc)


def main():
    clean_scene()
    res = build()
    check_paths(res["paths"], res["points"])
    C.write_paths(MODULE, res["paths"], res["points"])
    log("built; objects:", len(bpy.data.objects), "triangles:", count_triangles())
    still = arg("--still")
    if "--no-render" in C.ARGS or not still:
        PARAMS.dump()
        return
    build_placeholders(res["mats"])
    names = ["street", "aerial", "tower_cut", "fill_detail", "plume"] if still == "all" else [still]
    for nme in names:
        render_still(nme, "--preview" in C.ARGS, res)
    PARAMS.dump()


# ---------------------------------------------------------------------------
# Circulating water: pumphouse, culvert, buried pipes, trenches
# ---------------------------------------------------------------------------
class Circulating:
    """Pumphouse near the basin, culvert from the basin, supply and return lines (2 lines each), trench strips."""

    def __init__(self, T):
        self.T = T
        self.P = Vector((*PL("site.cw_pumphouse_center_xy"), 0.0))
        self.sup_exit = PL("site.connections.cw_supply_entry")
        self.ret_exit = PL("site.connections.cw_return_exit")
        self.n_pumps = int(PL("circulating_water.pump_count"))
        self.pipe_r = T.pipe_r
        self.house = (p_("pumphouse.length", 52.0, "pumphouse length along x (m)"), p_("pumphouse.width", 28.0, "pumphouse width along y (m)"),
                      p_("pumphouse.height", 13.0, "pumphouse eave height above grade (m)"))
        self.pump_dx = p_("pumphouse.pump_spacing", 9.0, "pump spacing (m)")
        self.line_gap = p_("pipes.line_gap", 12.0, "spacing between the two lines of a pair (m)")
        self.z_pipe = self.sup_exit[2]
        T.riser_off = max(T.riser_off, 5.0)
        # pump positions: row along x on the north half of the building
        self.pump_xy = [(self.P.x + (i - (self.n_pumps - 1) / 2) * self.pump_dx, self.P.y + 2.0) for i in range(self.n_pumps)]
        hl, hw, hh = self.house
        self.y_line = [self.P.y - 6.0, self.P.y - 6.0 - self.line_gap]  # y of the 2 supply legs
        self.x_sup = [self.sup_exit[0], self.sup_exit[0] + self.line_gap]
        self.z_bell = GRADE - 7.5
        self.z_head = GRADE + 2.0
        self.z_deck = GRADE + 0.5
        self.culvert_r = 1.3

    def supply_polylines(self):
        """Two supply lines (pump side -> turbine building), followed one first."""
        s0 = self.sup_exit
        lines = []
        for i in range(2):
            ys = self.y_line[i]
            xs = self.x_sup[i]
            first = [px for j, (px, py) in enumerate(self.pump_xy) if j % 2 == i]
            xstart = max(first)
            pts = [V(xstart, ys, self.z_pipe), V(xs, ys, self.z_pipe), V(xs, s0[1], self.z_pipe)]
            lines.append(pts)
        return lines

    def followed_pump(self):
        return self.pump_xy[0]

    def pump_path(self):
        """Culvert end -> sump -> pump 0 bell -> column -> discharge head -> down into the supply line (flow order)."""
        px, py = self.followed_pump()
        ys = self.y_line[0]
        pts = [V(px + 9.0, self.P.y + hw_half(self) - 1.0, self.culv_end_z), V(px + 4.0, py + 5.0, self.z_bell + 2.0),
               V(px, py + 0.8, self.z_bell), V(px, py, self.z_bell + 1.0), V(px, py, self.z_head),
               V(px, py - 3.0, self.z_head), V(px, ys, self.z_head - 2.0), V(px, ys, self.z_pipe)]
        return pts

    def culvert_points(self):
        T = self.T
        dvec = (self.P - T.c)
        dvec.z = 0
        dvec.normalize()
        mouth = T.c + dvec * (T.basin_r + 1.3)
        hl, hw, hh = self.house
        px = self.followed_pump()[0]
        north_y = self.P.y + hw / 2
        far = V(px + 9.0, north_y + 12.0, 0)
        z0 = GRADE - 2.0
        self.culv_end_z = GRADE - 4.6
        pts = [V(*(T.c + dvec * (T.basin_r - 0.8)).to_tuple()[:2], z0), V(mouth.x, mouth.y, z0),
               V(far.x + 14.0, far.y, z0 - 1.0), V(far.x, far.y, z0 - 1.6), V(far.x, north_y - 1.0, self.culv_end_z)]
        return pts

    def paths(self):
        """Liquid fate segments after the fill: tower_rain, tower_basin, cw_pumps, cw_supply_pipe (point lists)."""
        T = self.T
        res = {}
        film_bot = T.film_line(T.z_e, T.z_fill_bot)
        fall = [film_bot[-1], V(film_bot[-1].x + 0.05, film_bot[-1].y, T.water_z)]
        res["tower_rain"] = film_bot + [V(film_bot[-1].x, film_bot[-1].y, film_bot[-1].z - 0.6 * (i + 1) / 10) for i in range(10)] + \
            [V(fall[-1].x, fall[-1].y, T.water_z)]
        land = res["tower_rain"][-1]
        cp = self.culvert_points()
        d = (cp[0] - T.c)
        dip = [land, V(land.x + 0.4, land.y, T.water_z - 0.5), V(land.x + 1.5, land.y - 0.5, GRADE - 1.4)]
        mid_az = math.atan2(d.y, d.x)
        # swim from the landing point to the outlet at mid depth along an arc through the basin
        a0 = math.atan2(land.y - T.c.y, land.x - T.c.x)
        r0 = math.hypot(land.x - T.c.x, land.y - T.c.y)
        da = (mid_az - a0 + math.pi) % (2 * math.pi) - math.pi
        swim = []
        for t in np.linspace(0.25, 1.0, 12):
            a = a0 + da * t
            r = r0 + (T.basin_r - 0.8 - r0) * t ** 1.5
            swim.append(V(T.c.x + r * math.cos(a), T.c.y + r * math.sin(a), GRADE - 1.4 + (cp[0].z - (GRADE - 1.4)) * t))
        basin = smooth_poly(dip + swim + cp[1:], 3.0, 0.4)
        res["tower_basin"] = basin
        pp = self.pump_path()
        res["cw_pumps"] = smooth_poly([basin[-1]] + pp[1:], 1.8, 0.25)
        sup = self.supply_polylines()[0]
        res["cw_supply_pipe"] = smooth_poly([res["cw_pumps"][-1]] + sup[1:], 10.0, 0.5)
        res["cw_supply_pipe"][-1] = V(*self.sup_exit)
        return res

    # -- meshes ---------------------------------------------------------------
    def build(self, mats):
        T = self.T
        self.culvert_points()
        mb_int = MB()
        mb_pipe = MB()
        for pts in self.supply_polylines():
            line = smooth_poly([V(*p) for p in pts], 12.0, 0.6)
            mb_pipe.tube(line, self.pipe_r, 18, "pipe_buried")
        # second return line is built by the tower interior; culvert here
        cp = smooth_poly(self.culvert_points(), 8.0, 0.6)
        # square concrete culvert (box swept by hand as rings)
        mb_pipe.tube(cp, self.culvert_r, 4, "concrete")
        res = {"pipes": mb_pipe.finish("cw_buried_pipes", "interior", mats)}
        res.update(self.build_house(mats))
        return res

    def build_house(self, mats):
        hl, hw, hh = self.house
        P = self.P
        z0 = GRADE
        walls = MB()   # removable: roof, south wall, deck
        keep = MB()    # kept walls
        inner = MB()
        t = 0.5
        # kept walls: north, east, west (concrete lower 6 m, cladding above)
        for (cx, cy, sx, sy) in ((0, hw / 2, hl, t), (hl / 2, 0, t, hw), (-hl / 2, 0, t, hw)):
            keep.box((P.x + cx, P.y + cy, z0 + 3.0), (sx, sy, 6.0), mat="concrete")
            keep.box((P.x + cx, P.y + cy, z0 + 6.0 + (hh - 6.0) / 2), (sx, sy, hh - 6.0), mat="cladding")
        # louvres on the north wall
        for k in range(6):
            x = P.x - hl / 2 + 5 + k * 8.0
            for j in range(10):
                keep.box((x, P.y + hw / 2 + 0.2, z0 + 7.5 + j * 0.28), (4.0, 0.25, 0.1), rot=0, mat="steel_structure")
        # south wall (removable) with doors
        walls.box((P.x, P.y - hw / 2, z0 + 3.0), (hl, t, 6.0), mat="concrete")
        walls.box((P.x, P.y - hw / 2, z0 + 6.0 + (hh - 6.0) / 2), (hl, t, hh - 6.0), mat="cladding")
        for dx in (-16.0, 16.0):
            walls.box((P.x + dx, P.y - hw / 2 - 0.3, z0 + 2.2), (4.2, 0.15, 4.4), mat="steel_structure")
        # roof (removable): shallow gable
        for sgn in (-1, 1):
            walls.box((P.x, P.y + sgn * hw / 4, z0 + hh + 0.5), (hl + 1.0, hw / 2 + 0.6, 0.35), mat="roof",
                      tilt=Matrix.Rotation(math.radians(sgn * -4.0), 3, "X"))
        # deck over the sump (removable)
        walls.box((P.x, P.y, self.z_deck - 0.3), (hl - 1.0, hw - 1.0, 0.6), mat="concrete")
        # interior: pumps, discharge piping, crane rail
        for i, (px, py) in enumerate(self.pump_xy):
            inner.cyl(V(px, py, self.z_bell - 1.0), V(px, py, self.z_head), 0.9, 0.9, sides=20, mat="pipe_paint", caps=False)
            inner.cyl(V(px, py, self.z_bell - 1.4), V(px, py, self.z_bell), 1.5, 0.9, sides=20, mat="pipe_paint")
            inner.cyl(V(px, py, self.z_deck), V(px, py, self.z_deck + 1.2), 1.6, 1.6, sides=20, mat="concrete")
            inner.cyl(V(px, py, self.z_deck + 1.2), V(px, py, self.z_deck + 5.0), 1.45, 1.45, sides=24, mat="steel_clad")
            inner.cyl(V(px, py, self.z_deck + 5.0), V(px, py, self.z_deck + 5.6), 1.1, 0.4, sides=24, mat="steel_clad")
            ys = self.y_line[i % 2]
            inner.tube(smooth_poly([V(px, py, self.z_head), V(px, py - 3.0, self.z_head), V(px, ys, self.z_head - 2.0), V(px, ys, self.z_pipe)], 1.8, 0.4),
                       0.6, 12, "pipe_paint")
        for sg in (-1, 1):
            inner.box((P.x, P.y + sg * (hw / 2 - 2.0), z0 + hh - 2.0), (hl - 2, 0.5, 0.7), mat="steel_structure")
        # sump walls (visible when deck removed): pit floor
        inner.box((P.x, P.y, self.z_bell - 2.2), (hl - 2.0, hw - 2.0, 0.6), mat="concrete")
        out = {"house_kept": keep.finish("pumphouse_walls", "exterior_kept", mats, smooth=False),
               "house_removable": walls.finish("pumphouse_removable", "exterior_removable", mats, smooth=False),
               "house_inner": inner.finish("pumphouse_interior", "interior", mats)}
        return out


def hw_half(cw):
    return cw.house[1] / 2


# ---------------------------------------------------------------------------
# Plume (VDB density grid from the CFD points, or from a parametric placeholder)
# ---------------------------------------------------------------------------
PLUME_CFD = os.path.join(ROOT, "out", "cfd_tower", "plume_points.json")
PLUME_VDB = os.path.join(ROOT, "out", "site_plume.vdb")


def parametric_plume_points(T, n=450000):
    """Placeholder plume: a bent buoyant column, dense and wide at the exit, thinning and widening while drifting downwind."""
    rng = np.random.default_rng(5)
    wind = ang(float(PL("ambient.wind_toward_deg")))
    z_top = zg(T.H)
    r_e = tower_radius(T.H) * 0.97
    hmax = p_("plume.rise_m", 230.0, "placeholder plume: vertical rise above the tower top (m)")
    dmax = p_("plume.drift_m", 420.0, "placeholder plume: downwind drift at the end of the visible plume (m)")
    grow = p_("plume.growth", 1.25, "placeholder plume: radius growth, in exit radii over the visible length")
    t = rng.random(n) ** 1.15
    drift = dmax * t ** 1.3
    rise = hmax * (1 - (1 - t) ** 1.8)
    wob = 7.0 * np.sin(6.0 * t + 1.0) * t
    cen = np.stack([T.c.x + wind.x * drift - wind.y * wob, T.c.y + wind.y * drift + wind.x * wob, z_top + rise], axis=1)
    dd = np.stack([wind.x * dmax * 1.3 * t ** 0.3, wind.y * dmax * 1.3 * t ** 0.3, hmax * 1.8 * (1 - t) ** 0.8], axis=1)
    tang = dd / np.linalg.norm(dd, axis=1)[:, None]
    e1 = np.cross(tang, np.array([0, 0, 1.0]))
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(tang, e1)
    R = r_e * (0.95 + grow * t ** 0.75)
    rho = R * np.sqrt(rng.random(n))
    th = rng.random(n) * 2 * np.pi
    pts = cen + e1 * (rho * np.cos(th))[:, None] + e2 * (rho * np.sin(th))[:, None]
    lwc = np.exp(-2.4 * t) * (1.0 - np.clip((t - 0.62) / 0.38, 0, 1) ** 1.5) * np.exp(-1.6 * (rho / R) ** 2)
    return pts, lwc, 3.0


def load_plume_points(T):
    """(points Nx3, lwc N, cell size, source name). CFD file if present, else the parametric placeholder."""
    if os.path.exists(PLUME_CFD):
        import json
        with open(PLUME_CFD, encoding="utf-8") as fh:
            d = json.load(fh)
        a = np.asarray(d["points"], dtype=np.float64)
        if len(a):
            return a[:, :3], np.clip(a[:, 3], 0.0, None), float(d.get("cell_m", 4.0)), "cfd"
    pts, lwc, cell = parametric_plume_points(T)
    return pts, lwc, cell, "parametric"


def gauss3(a, sigma):
    """Separable Gaussian blur with numpy only (Blender's Python has no scipy)."""
    rad = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    k /= k.sum()
    for ax in range(3):
        pad = [(0, 0)] * 3
        pad[ax] = (rad, rad)
        b = np.pad(a, pad)
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            sl = [slice(None)] * 3
            sl[ax] = slice(i, i + a.shape[ax])
            out += w * b[tuple(sl)]
        a = out
    return a


def value_noise(shape, cell, seed):
    """Smooth value noise in [0, 1) on a grid of the given shape, lattice spacing `cell` voxels (trilinear, numpy only)."""
    rng = np.random.default_rng(seed)
    n = [int(math.ceil(s / cell)) + 2 for s in shape]
    a = rng.random(tuple(n))
    for ax in range(3):
        c = np.arange(shape[ax]) / cell
        i0 = np.floor(c).astype(int)
        f = c - i0
        f = f * f * (3.0 - 2.0 * f)
        sh = [1, 1, 1]
        sh[ax] = -1
        a = np.take(a, i0, axis=ax) * (1.0 - f).reshape(sh) + np.take(a, i0 + 1, axis=ax) * f.reshape(sh)
    return a.astype(np.float32)


def write_plume_vdb(pts, lwc, cell, vs=None, T=None):
    import openvdb as vdb
    vs = vs or p_("plume.voxel_m", 3.0, "plume density grid voxel size (m)")
    lo = pts.min(axis=0) - 4 * vs
    hi = pts.max(axis=0) + 4 * vs
    shape = np.ceil((hi - lo) / vs).astype(int)
    idx = np.floor((pts - lo) / vs).astype(int)
    grid = np.zeros(shape, dtype=np.float64)
    cnt = np.zeros(shape, dtype=np.float64)
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), lwc)
    np.add.at(cnt, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    sigma = max(1.0, 0.6 * cell / vs) if cell > vs else 1.3
    grid = gauss3(grid, sigma)
    if T is not None:  # no fog outside the shell below the tower top (the blur would otherwise leak through the wall)
        hs = np.linspace(0.0, T.H, 200)
        rs = np.array([tower_radius(h) for h in hs])
        xs = lo[0] + vs * (np.arange(shape[0]) + 0.5)
        ys = lo[1] + vs * (np.arange(shape[1]) + 0.5)
        zs = lo[2] + vs * (np.arange(shape[2]) + 0.5)
        RR = np.hypot(xs[:, None] - T.c.x, ys[None, :] - T.c.y)
        rsh = np.interp(zs - GRADE, hs, rs) - 2.5
        z_top = zg(T.H)
        # soft transitions only (a hard mask at the tower top made a flat lower edge of the plume, a right angle with the shell)
        outside_w = smoothstep(0.0, 10.0, RR[:, :, None] - rsh[None, None, :])
        below_w = 1.0 - smoothstep(z_top - 8.0, z_top + 6.0, zs)
        grid *= 1.0 - outside_w * below_w[None, None, :]
        hh = np.clip(zs - GRADE, 0.0, None)
        prof = p_("plume.in_tower_fraction", 0.5, "mist density kept just above the fill (fades with height so the inside of the shell stays readable)") \
            * np.exp(-np.clip(hh - CT("spray_above_grade") - 3.0, 0.0, None) / p_("plume.in_tower_scale_m", 9.0, "height scale of the in-tower mist (m)"))
        # density ramp at the exit: the mist builds up over the last tens of metres inside the shell and comes out as a column. The start height of
        # the ramp depends on the radius (dome) and on a 3D noise, so that no iso-density surface is a horizontal plane
        nz_r = value_noise(shape, 9, 3) * 0.7 + value_noise(shape, 4, 4) * 0.3
        r_norm = (RR / tower_radius(T.H))[:, :, None]
        z_thr = z_top - p_("plume.ramp_in_m", 70.0, "the in-tower mist builds up over this height below the exit (m)") * (0.15 + 1.0 * nz_r) + 28.0 * np.clip(r_norm, 0.0, 1.2) ** 2
        ramp = smoothstep(z_thr, z_thr + p_("plume.ramp_len_m", 80.0, "length of the density ramp (m)"), zs[None, None, :])
        grid *= prof[None, None, :] + (1.0 - prof[None, None, :]) * ramp
        # a soft irregular boundary: occupancy blurred over about 15 m, eroded by a low frequency noise (never a straight edge)
        occ = gauss3((grid > 0.02 * max(float(grid.max()), 1e-9)).astype(np.float64), p_("plume.edge_sigma_vox", 4.5, "plume boundary softness (voxels)"))
        nz = value_noise(shape, 11, 7) * 0.65 + value_noise(shape, 5, 8) * 0.35
        dens = np.clip((occ - 0.20 - 0.30 * (nz - 0.5)) / 0.45, 0.0, 1.0)
        grid *= dens * dens * (3.0 - 2.0 * dens)
    ref = np.percentile(grid[grid > 0], 99.0) if np.any(grid > 0) else 1.0
    grid = np.clip(grid / ref, 0.0, 1.3).astype(np.float32)
    grid[grid < 0.01] = 0.0
    g = vdb.FloatGrid()
    g.copyFromArray(grid)
    g.transform = vdb.createLinearTransform(voxelSize=vs)
    g.transform.postTranslate(tuple(lo + vs * 0.5))
    g.name = "density"
    os.makedirs(os.path.dirname(PLUME_VDB), exist_ok=True)
    vdb.write(PLUME_VDB, [g])
    return lo, hi


def build_plume(mats, T):
    pts, lwc, cell, src = load_plume_points(T)
    # drop fog outside the shell below the tower top (CFD cells around the air inlet): keep the plume above and the air inside
    z_top = zg(T.H)
    rr = np.hypot(pts[:, 0] - T.c.x, pts[:, 1] - T.c.y)
    r_shell = np.array([tower_radius(max(h, 0.0)) for h in np.clip(pts[:, 2] - GRADE, 0.0, T.H)])
    keep = (pts[:, 2] > z_top - 1.0) | (rr < r_shell - 1.5)
    pts, lwc = pts[keep], lwc[keep]
    lo, hi = write_plume_vdb(pts, lwc, cell, T=T)
    vol = bpy.data.volumes.new("site_plume_volume")
    vol.filepath = PLUME_VDB
    vol.is_sequence = False
    ob = bpy.data.objects.new("site_plume", vol)
    coll(MODULE, "plume").objects.link(ob)
    vol.materials.append(mats["plume"])
    log(f"plume from {src}: {len(pts)} points, bbox {np.round(lo)} .. {np.round(hi)}")
    return ob


# ---------------------------------------------------------------------------
# Ground, trenches, roads, fence
# ---------------------------------------------------------------------------
PLANT_BOX = (p_("ground.x0", -170.0, "flat plant platform: min x (m)"), p_("ground.x1", 470.0, "flat plant platform: max x (m)"),
             p_("ground.y0", -345.0, "flat plant platform: min y (m)"), p_("ground.y1", 330.0, "flat plant platform: max y (m)"))
FENCE_BOX = (-130.0, 440.0, -300.0, 290.0)
GATE_X = 100.0
PLANT_MID = Vector((150.0, -20.0, 0.0))


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def relief(x, y):
    """Terrain height above grade: zero on the plant platform, gentle swells beyond 450 m, hills toward the horizon."""
    d = np.hypot(x - PLANT_MID.x, y - PLANT_MID.y)
    a1 = smoothstep(450.0, 1500.0, d)
    a2 = smoothstep(1400.0, 3200.0, d)
    h = (9.0 * np.sin(x / 410.0 + 1.3) * np.sin(y / 520.0 + 0.4) + 5.0 * np.sin(x / 173.0 + y / 231.0 + 2.0)
         + 3.0 * np.sin(x / 71.0 - y / 93.0))
    ang_ = np.arctan2(y - PLANT_MID.y, x - PLANT_MID.x)
    hills = 14.0 * (0.55 + 0.45 * np.sin(ang_ * 5.0 + 1.0)) * (0.6 + 0.4 * np.sin(ang_ * 13.0 + x / 900.0))
    return a1 * h + a2 * hills


def offset_polyline(pts, half_w):
    """Left and right offsets (horizontal) of a dense polyline."""
    left, right = [], []
    n = len(pts)
    for i, p in enumerate(pts):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        t = Vector((b.x - a.x, b.y - a.y, 0.0))
        if t.length < 1e-9:
            t = Vector((1, 0, 0))
        t.normalize()
        nrm = Vector((-t.y, t.x, 0.0))
        left.append(p + nrm * half_w)
        right.append(p - nrm * half_w)
    return left, right


class Ground:
    def __init__(self, T, circ):
        self.T, self.circ = T, circ
        self.trench_half = circ.pipe_r + 1.7
        self.strips = []  # dense center lines (horizontal) of the buried lines, clipped outside the tower
        self._hash = None

    def trench_lines(self):
        T, circ = self.T, self.circ
        lines = []
        ch = T.distribution_chain()
        lines.append(("return_a", ch["cw_return_pipe"]))
        lines.append(("return_b", T.second_line))
        for i, pts in enumerate(circ.supply_polylines()):
            lines.append((f"supply_{i}", smooth_poly([V(*p) for p in pts], 12.0, 1.0)))
        lines.append(("culvert", smooth_poly(circ.culvert_points(), 8.0, 1.0)))
        out = []
        for name, pts in lines:
            seg = [p for p in pts if (Vector((p.x - T.c.x, p.y - T.c.y, 0)).length > T.basin_r + 1.0 or name == "culvert" and
                                       Vector((p.x - T.c.x, p.y - T.c.y, 0)).length > T.basin_r + 1.8)]
            # keep only the horizontal part, remove vertical risers
            seg = [p for p in seg if p.z < GRADE - 0.5]
            if len(seg) > 2:
                out.append((name, seg))
        return out

    def near_trench(self, x, y, margin=0.0):
        """True if (x, y) lies within the trench half width of a buried line."""
        if self._hash is None:
            self._hash = {}
            for name, pts in self.strips:
                for p in pts:
                    self._hash.setdefault((int(p.x // 6), int(p.y // 6)), []).append(p)
        r = self.trench_half + margin
        kx, ky = int(x // 6), int(y // 6)
        for i in (-1, 0, 1, 2) if r > 6 else (-1, 0, 1):
            for j in (-1, 0, 1, 2) if r > 6 else (-1, 0, 1):
                for p in self._hash.get((kx + i, ky + j), ()):
                    if (p.x - x) ** 2 + (p.y - y) ** 2 < r * r:
                        return True
        return False

    def build(self, mats):
        T = self.T
        self.strips = self.trench_lines()
        self._hash = None
        res = {}
        # --- trench walls, floor and the removable ground strip ---------------
        mb_tr = MB()
        mb_cut = MB()
        mb_strip = MB()
        for name, pts in self.strips:
            pts = [Vector((p.x, p.y, 0.0)) for p in pts]
            zf = (self.circ.z_pipe - self.circ.pipe_r - 0.5) if name != "culvert" else GRADE - 6.0
            if name.startswith("return"):
                zf = T.z_deep - self.circ.pipe_r - 0.5
            left, right = offset_polyline(pts, self.trench_half)
            n = len(pts)
            for i in range(n - 1):
                a, b, c_, d = left[i], left[i + 1], right[i + 1], right[i]
                top_z = GRADE
                # walls (earth) and floor
                mb_tr.quad(mb_tr.v((a.x, a.y, top_z)), mb_tr.v((b.x, b.y, top_z)), mb_tr.v((b.x, b.y, zf)), mb_tr.v((a.x, a.y, zf)), "earth")
                mb_tr.quad(mb_tr.v((c_.x, c_.y, top_z)), mb_tr.v((d.x, d.y, top_z)), mb_tr.v((d.x, d.y, zf)), mb_tr.v((c_.x, c_.y, zf)), "earth")
                mb_tr.quad(mb_tr.v((a.x, a.y, zf)), mb_tr.v((b.x, b.y, zf)), mb_tr.v((c_.x, c_.y, zf)), mb_tr.v((d.x, d.y, zf)), "earth")
                # strip (top and thickness)
                zt, zb = GRADE, GRADE - 0.6
                mb_strip.quad(mb_strip.v((a.x, a.y, zt)), mb_strip.v((d.x, d.y, zt)), mb_strip.v((c_.x, c_.y, zt)), mb_strip.v((b.x, b.y, zt)), "grass")
                mb_strip.quad(mb_strip.v((a.x, a.y, zb)), mb_strip.v((b.x, b.y, zb)), mb_strip.v((c_.x, c_.y, zb)), mb_strip.v((d.x, d.y, zb)), "earth")
                mb_strip.quad(mb_strip.v((a.x, a.y, zt)), mb_strip.v((b.x, b.y, zt)), mb_strip.v((b.x, b.y, zb)), mb_strip.v((a.x, a.y, zb)), "earth")
                mb_strip.quad(mb_strip.v((d.x, d.y, zt)), mb_strip.v((d.x, d.y, zb)), mb_strip.v((c_.x, c_.y, zb)), mb_strip.v((c_.x, c_.y, zt)), "earth")
                # cutter prism (top above grade, bottom below the slab)
                zc0, zc1 = GRADE - 5.0, GRADE + 1.0
                vs = [mb_cut.v((q.x, q.y, z)) for q in (a, b, c_, d) for z in (zc0, zc1)]
                # faces of the box: indices (q*2 + z)
                mb_cut.quad(vs[1], vs[3], vs[5], vs[7], "earth")
                mb_cut.quad(vs[0], vs[6], vs[4], vs[2], "earth")
                mb_cut.quad(vs[0], vs[2], vs[3], vs[1], "earth")
                mb_cut.quad(vs[4], vs[6], vs[7], vs[5], "earth")
                mb_cut.quad(vs[2], vs[4], vs[5], vs[3], "earth")
                mb_cut.quad(vs[0], vs[1], vs[7], vs[6], "earth")
        bmesh.ops.remove_doubles(mb_tr.bm, verts=mb_tr.bm.verts, dist=0.005)
        res["trench"] = mb_tr.finish("cw_trench", "interior", mats, smooth=False)
        strip = mb_strip.finish("cw_ground_strip", "exterior_removable", mats, smooth=False)
        res["strip"] = strip
        cutter = mb_cut.finish("_trench_cutter", "interior", mats, smooth=False)
        # --- platform slab with the trench cut out ---------------------------
        x0, x1, y0, y1 = PLANT_BOX
        ms = MB()
        ms.box(((x0 + x1) / 2, (y0 + y1) / 2, GRADE - 1.5), (x1 - x0, y1 - y0, 3.0), mat="grass")
        slab = ms.finish("ground_platform", "exterior_kept", mats, smooth=False)
        bm_ = slab.modifiers.new("trench", "BOOLEAN")
        bm_.operation = "DIFFERENCE"
        bm_.solver = "EXACT"
        bm_.object = cutter
        bm_.use_self = True
        bpy.context.view_layer.objects.active = slab
        slab.select_set(True)
        bpy.ops.object.modifier_apply(modifier="trench")
        bpy.data.objects.remove(cutter, do_unlink=True)
        res["slab"] = slab
        res["coarse"] = self.build_coarse(mats)
        res["gravel"] = self.build_gravel_zones(mats)
        return res

    def build_coarse(self, mats):
        x0, x1, y0, y1 = PLANT_BOX
        far = 3500.0

        def axis(a0, a1, first):
            left, st, v = [], first, a0
            while v > -far + PLANT_MID.x if a0 > 0 else v > -far:
                v -= st
                left.append(v)
                st *= 1.18
            right, st, v = [], first, a1
            while v < far + PLANT_MID.x:
                v += st
                right.append(v)
                st *= 1.18
            return left[::-1] + [a0, a1] + right

        xs = np.array(axis(x0, x1, 40.0))
        ys = np.array(axis(y0, y1, 40.0))
        ys[:] = ys
        # refine: split every cell once in the near zone so relief stays smooth
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        Z = GRADE + relief(X, Y)
        # zero relief exactly on the platform border
        mb = MB()
        vid = {}
        for i in range(len(xs)):
            for j in range(len(ys)):
                vid[(i, j)] = None
        ix0, ix1 = int(np.where(xs == x0)[0][0]), int(np.where(xs == x1)[0][0])
        iy0, iy1 = int(np.where(ys == y0)[0][0]), int(np.where(ys == y1)[0][0])
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                if ix0 <= i < ix1 and iy0 <= j < iy1:
                    continue
                for (a, b) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                    if vid[(a, b)] is None:
                        vid[(a, b)] = mb.v((float(X[a, b]), float(Y[a, b]), float(Z[a, b])))
                mb.quad(vid[(i, j)], vid[(i + 1, j)], vid[(i + 1, j + 1)], vid[(i, j + 1)], "grass")
        return mb.finish("ground_far", "exterior_kept", mats, smooth=False)

    def build_gravel_zones(self, mats):
        """Gravel yards around the buildings and the apron around the tower (apron cells over a trench are removable)."""
        mb, mr = MB(), MB()
        T = self.T
        # apron around the tower
        Rw = T.basin_r + 1.3
        Ra = Rw + p_("tower.apron_width", 14.0, "paved apron width around the basin (m)")
        nang, nrad = 540, 4
        for i in range(nang):
            for j in range(nrad):
                a0, a1 = 2 * math.pi * i / nang, 2 * math.pi * (i + 1) / nang
                r0, r1 = Rw + (Ra - Rw) * j / nrad, Rw + (Ra - Rw) * (j + 1) / nrad
                am, rm = (a0 + a1) / 2, (r0 + r1) / 2
                m = mr if self.near_trench(T.c.x + rm * math.cos(am), T.c.y + rm * math.sin(am), 0.4) else mb
                z = GRADE + 0.03
                m.quad(m.v((T.c.x + r0 * math.cos(a0), T.c.y + r0 * math.sin(a0), z)), m.v((T.c.x + r1 * math.cos(a0), T.c.y + r1 * math.sin(a0), z)),
                       m.v((T.c.x + r1 * math.cos(a1), T.c.y + r1 * math.sin(a1), z)), m.v((T.c.x + r0 * math.cos(a1), T.c.y + r0 * math.sin(a1), z)), "gravel")
        # gravel yard of the power block: 2 m cells so that the strip over a buried line can be lifted
        gx0, gx1, gy0, gy1 = -100.0, 218.0, -100.0, 72.0
        step = 2.0
        for xi in np.arange(gx0, gx1, step):
            for yi in np.arange(gy0, gy1, step):
                m = mr if self.near_trench(xi + 1, yi + 1, 1.3) else mb
                zz = GRADE + 0.02
                m.quad(m.v((xi, yi, zz)), m.v((xi + step, yi, zz)), m.v((xi + step, yi + step, zz)), m.v((xi, yi + step, zz)), "gravel")
        return {"apron": mb.finish("site_apron", "exterior_kept", mats, smooth=False),
                "apron_removable": mr.finish("site_apron_removable", "exterior_removable", mats, smooth=False)}


def ribbon(mb, pts, width, z, mat, remover=None, rm_mb=None, dz_step=0.0):
    """Flat ribbon along dense pts. Quads for which remover(x, y) is true go to rm_mb."""
    left, right = offset_polyline(pts, width / 2)
    for i in range(len(pts) - 1):
        a, b, c_, d = left[i], left[i + 1], right[i + 1], right[i]
        cx, cy = (a.x + c_.x) / 2, (a.y + c_.y) / 2
        m = rm_mb if (remover and rm_mb and remover(cx, cy)) else mb
        m.quad(m.v((a.x, a.y, z)), m.v((d.x, d.y, z)), m.v((c_.x, c_.y, z)), m.v((b.x, b.y, z)), mat)


def dashes(mb, pts, width, z, mat, on=3.0, off=6.0, remover=None, rm_mb=None):
    """Dashed line along a dense polyline (one ribbon per dash)."""
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    s, tot = 0.0, cum[-1]
    j = 0
    while s < tot - on:
        seg = []
        for t in np.arange(s, s + on + 1e-6, 0.75):
            while j < len(cum) - 2 and cum[j + 1] < t:
                j += 1
            f = (t - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
            seg.append(pts[j].lerp(pts[j + 1], min(max(f, 0), 1)))
        j = 0
        ribbon(mb, seg, width, z, mat, remover, rm_mb)
        s += on + off


def build_roads(mats, G):
    """Roads with markings, parking lot, cars. Quads above a buried line go to site_exterior_removable (the strip reveal)."""
    mb, mr = MB(), MB()
    mark, mark_r = MB(), MB()
    rem = G.near_trench
    z = GRADE + 0.04
    zl = GRADE + 0.065
    roads = []

    def R(pts, w, radius=14.0, step=1.5, lines=True, closed=False, center="dash", edge=True):
        pts = [V(*p) for p in pts]
        if closed:
            pts = pts + [pts[0]]
        dense = smooth_poly(pts, radius, step)
        roads.append((dense, w, lines, center, edge))
        return dense

    x0, x1 = -1500.0, 1800.0
    R([(x0, -330.0, 0), (x1, -330.0, 0)], 8.0, 1.0, 3.0)
    R([(GATE_X, -326.0, 0), (GATE_X, -105.0, 0)], 7.0, 10.0)
    R([(-85.0, -105.0, 0), (200.0, -105.0, 0), (200.0, 66.0, 0), (-85.0, 66.0, 0), (-85.0, -105.0, 0)], 7.0, 14.0)
    R([(200.0, 66.0, 0), (255.0, 68.0, 0), (G.T.c.x, G.T.c.y - 100.0, 0)], 6.0, 20.0)
    ring = [(G.T.c.x + 100.0 * math.cos(2 * math.pi * k / 96), G.T.c.y + 100.0 * math.sin(2 * math.pi * k / 96), 0) for k in range(96)]
    R(ring, 6.0, 5.0, 1.5, closed=True)
    R([(255.0, 66.0, 0), (255.0, 80.0, 0)], 6.0, 3.0)
    R([(GATE_X, -222.0, 0), (126.0, -222.0, 0)], 6.0, 3.0, lines=False)
    R([(-20.0, -277.0, 0), (GATE_X, -277.0, 0)], 7.0, 3.0)
    R([(-85.0, 0.0, 0), (-140.0, 0.0, 0), (-140.0, -125.0, 0), (GATE_X, -125.0, 0)], 6.0, 20.0)
    for k, (dense, w, lines, center, edge) in enumerate(roads):
        ribbon(mb, dense, w, z + 0.002 * (k % 5), "asphalt", rem, mr)
        if lines:
            dashes(mark, dense, 0.15, zl, "paint_line", 3.0, 6.0, rem, mark_r)
            for sg in (-1, 1):
                l_, r_ = offset_polyline(dense, w / 2 - 0.35)
                ribbon(mark, l_ if sg > 0 else r_, 0.14, zl, "paint_line", rem, mark_r)
    # parking lot: asphalt pad, stall lines, cars
    px0, px1, py0, py1 = -20.0, 92.0, -296.0, -262.0
    pad = [V(px0, py0, 0), V(px1, py0, 0), V(px1, py1, 0), V(px0, py1, 0)]
    mb.box(((px0 + px1) / 2, (py0 + py1) / 2, GRADE + 0.02), (px1 - px0, py1 - py0, 0.04), mat="asphalt_dark")
    rng = random.Random(4)
    car_cols = ["#1B1E22", "#7B7F84", "#C9CCCF", "#2B3A4C", "#5B1F1F", "#3B4A3D"]
    cars = MB()
    for row_y, sgn in ((py0 + 2.9, 1), (py1 - 2.9, -1)):
        x = px0 + 2.0
        while x < px1 - 2.0:
            mark.box((x, row_y - sgn * 0.0, zl), (0.1, 5.4, 0.01), mat="paint_line", caps=(False, True))
            if rng.random() < 0.5:
                cx = x + 1.3
                cy = row_y
                col = rng.choice(car_cols)
                mname = "car_" + col
                if mname not in mats:
                    mats[mname] = L3.principled(mname, col, 0.4, 0.3)
                cars.box((cx, cy, GRADE + 0.55), (1.8, 4.4, 0.7), mat=mname)
                cars.box((cx, cy - 0.1, GRADE + 1.2), (1.6, 2.3, 0.6), mat=mname)
                cars.box((cx, cy - 0.1, GRADE + 1.2), (1.62, 2.1, 0.5), mat="car_glass")
            x += 2.6
    mats.setdefault("car_glass", L3.principled("car_glass", "#0A0F14", 0.0, 0.08))
    out = {"roads": mb.finish("site_roads", "exterior_kept", mats, smooth=False),
           "roads_removable": mr.finish("site_roads_removable", "exterior_removable", mats, smooth=False),
           "marks": mark.finish("site_road_marks", "exterior_kept", mats, smooth=False),
           "marks_removable": mark_r.finish("site_road_marks_removable", "exterior_removable", mats, smooth=False),
           "cars": cars.finish("site_cars", "exterior_kept", mats)}
    return out


def build_fence(mats):
    """Perimeter fence (posts, chain link, barbed wire) with a gate in the south side where the access road enters."""
    x0, x1, y0, y1 = FENCE_BOX
    posts, mesh = MB(), MB()
    h = 2.4
    gate_w = 12.0
    sides = [((x0, y0), (x1, y0), True), ((x1, y0), (x1, y1), False), ((x1, y1), (x0, y1), False), ((x0, y1), (x0, y0), False)]
    for (a, b, south) in sides:
        a, b = V(a[0], a[1], 0), V(b[0], b[1], 0)
        L = (b - a).length
        d = (b - a).normalized()
        n = int(L // 3.0)
        runs = [(0.0, L)]
        if south:
            g0 = GATE_X - x0 - gate_w / 2
            runs = [(0.0, g0), (g0 + gate_w, L)]
        for (s0, s1) in runs:
            pa, pb = a + d * s0, a + d * s1
            mesh.quad(mesh.v((pa.x, pa.y, GRADE)), mesh.v((pb.x, pb.y, GRADE)), mesh.v((pb.x, pb.y, GRADE + h)), mesh.v((pa.x, pa.y, GRADE + h)), "fence_mesh")
            mesh.quad(mesh.v((pb.x, pb.y, GRADE)), mesh.v((pa.x, pa.y, GRADE)), mesh.v((pa.x, pa.y, GRADE + h)), mesh.v((pb.x, pb.y, GRADE + h)), "fence_mesh")
            for z in (GRADE + 0.06, GRADE + h):
                posts.cyl(V(pa.x, pa.y, z), V(pb.x, pb.y, z), 0.025, sides=4, mat="fence_post", caps=False)
            for k in range(3):  # barbed wire strands on outriggers
                zz = GRADE + h + 0.2 + 0.16 * k
                posts.cyl(V(pa.x, pa.y, zz), V(pb.x, pb.y, zz), 0.008, sides=3, mat="fence_post", caps=False)
            s = s0
            while s <= s1 + 0.01:
                p = a + d * s
                posts.box((p.x, p.y, GRADE + (h + 0.6) / 2), (0.1, 0.1, h + 0.6), mat="fence_post")
                s += 3.0
    # gate: posts, sliding leaf half open, guardhouse
    gx = GATE_X
    for sx in (-1, 1):
        posts.box((gx + sx * gate_w / 2, y0, GRADE + 1.5), (0.35, 0.35, 3.0), mat="concrete")
    posts.box((gx - gate_w / 2 - 0.5 + 3.0, y0 - 0.2, GRADE + 1.2), (6.0, 0.08, 2.0), mat="fence_post")
    posts.box((gx + gate_w / 2 + 6.0, y0 - 0.2, GRADE + 1.2), (0.1, 0.1, 2.4), mat="fence_post")
    guard = MB()
    guard.box((gx + 11.0, y0 + 5.0, GRADE + 1.6), (4.0, 5.0, 3.2), mat="cladding")
    guard.box((gx + 11.0, y0 + 5.0, GRADE + 3.3), (4.6, 5.6, 0.25), mat="roof")
    guard.box((gx + 11.0, y0 + 2.45, GRADE + 1.9), (3.0, 0.08, 1.0), mat="window_warm")
    guard.box((gx + 8.95, y0 + 5.0, GRADE + 1.9), (0.08, 3.0, 1.0), mat="window_warm")
    return {"fence": posts.finish("site_fence", "exterior_kept", mats, smooth=False),
            "fence_mesh": mesh.finish("site_fence_mesh", "exterior_kept", mats, smooth=False),
            "guard": guard.finish("site_guardhouse", "exterior_kept", mats, smooth=False)}


def insulator(mb, base, height, r=0.22, sheds=9, mat="ceramic"):
    """Ceramic post insulator: stack of discs on a core."""
    base = Vector(base)
    mb.cyl(base, base + V(0, 0, height), r * 0.6, r * 0.6, sides=10, mat=mat, caps=False)
    for k in range(sheds):
        z = base.z + height * (k + 0.5) / sheds
        mb.cyl(V(base.x, base.y, z - 0.03), V(base.x, base.y, z + 0.03), r * 1.5, r * 1.2, sides=14, mat=mat)


def lattice_pylon(mb, pos, h=44.0, base_w=7.5, yaw=0.0, width_top=2.0):
    """Lattice transmission pylon: 4 tapered legs, X bracing, 3 crossarms, earth wire peak. Returns attachment points of 6 conductors."""
    pos = Vector(pos)
    M = Matrix.Rotation(math.radians(yaw), 3, "Z")
    levels = [0.0, 0.14, 0.3, 0.46, 0.62, 0.78]

    def w_at(f):
        return base_w * (1 - f / 0.78 * (1 - width_top / base_w)) if f <= 0.78 else width_top

    def P(f, sx, sy):
        w = w_at(f) / 2
        return pos + M @ V(sx * w, sy * w, GRADE + f * h - GRADE)

    pole_r = 0.11
    for sx in (-1, 1):
        for sy in (-1, 1):
            for a, b in zip(levels[:-1], levels[1:]):
                mb.cyl(P(a, sx, sy), P(b, sx, sy), pole_r, pole_r * 0.9, sides=4, mat="steel_galv", caps=False)
            mb.cyl(P(levels[-1], sx, sy), P(0.84, sx * 0.0 + sx, sy) + V(0, 0, 0), pole_r * 0.8, pole_r * 0.8, sides=4, mat="steel_galv", caps=False) if False else None
    for a, b in zip(levels[:-1], levels[1:]):
        for (s0, s1, t0, t1) in ((-1, 1, -1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, -1, 1, -1)):
            # horizontal frames and cross diagonals on the four faces
            pass
        for (c0, c1) in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
            mb.cyl(P(a, *c0), P(b, *c1), 0.05, sides=4, mat="steel_galv", caps=False)
            mb.cyl(P(a, *c1), P(b, *c0), 0.05, sides=4, mat="steel_galv", caps=False)
            mb.cyl(P(b, *c0), P(b, *c1), 0.06, sides=4, mat="steel_galv", caps=False)
    # peak and crossarms
    top = pos + V(0, 0, h * 0.95)
    mb.cyl(P(0.78, -1, 0) * 0 + pos + V(0, 0, h * 0.78), top, 0.13, 0.08, sides=4, mat="steel_galv")
    pts = []
    for zf, span in ((0.62, 6.4), (0.74, 5.6), (0.86, 4.2)):
        z = h * zf
        for sg in (-1, 1):
            a = pos + M @ V(0, 0, z)
            b = pos + M @ V(0, sg * span, z - 0.4)
            mb.cyl(a, b, 0.09, 0.06, sides=4, mat="steel_galv")
            mb.cyl(pos + M @ V(0, 0, z + 1.2), b + V(0, 0, 0.1), 0.04, sides=4, mat="steel_galv", caps=False)
            # insulator string hanging down
            insulator(mb, V(b.x, b.y, b.z - 2.2), 2.2, 0.13, 8)
            pts.append(V(b.x, b.y, b.z - 2.3))
    pts.append(top)
    return pts


def catenary(p0, p1, sag, step=6.0):
    d = (p1 - p0)
    L = d.length
    n = max(4, int(L / step))
    out = []
    for i in range(n + 1):
        t = i / n
        q = p0.lerp(p1, t)
        q.z -= 4.0 * sag * t * (1 - t)
        out.append(q)
    return out


def build_switchyard(mats):
    """Switchyard with gantries, breakers, buses and transmission pylons with lines leaving the site."""
    S = Vector((*PL("site.switchyard_center_xy"), 0.0))
    mb, gantry, wires, pyl = MB(), MB(), MB(), MB()
    sx, sy = 96.0, 76.0
    mb.box((S.x, S.y, GRADE + 0.03), (sx, sy, 0.06), mat="gravel")
    mb.box((S.x, S.y, GRADE + 0.05), (sx - 0.0, 0.12, 0.02), mat="gravel")
    n_bays = 6
    bay_dx = 12.0
    xs = [S.x - bay_dx * (n_bays - 1) / 2 + bay_dx * i for i in range(n_bays)]
    z_bus = GRADE + 9.0
    for i, x in enumerate(xs):
        for k, dx in enumerate((-3.2, 0.0, 3.2)):
            xx = x + dx
            # circuit breaker: ceramic column on a steel frame
            mb.box((xx, S.y - 6.0, GRADE + 1.5), (0.9, 0.9, 3.0), mat="steel_structure")
            insulator(mb, V(xx, S.y - 6.0, GRADE + 3.0), 4.2, 0.28, 11)
            mb.box((xx, S.y - 6.0, GRADE + 7.4), (0.8, 0.8, 0.5), mat="steel_galv")
            # disconnect switch (post insulators + horizontal blade)
            mb.box((xx, S.y + 4.0, GRADE + 1.5), (0.5, 0.5, 3.0), mat="steel_structure")
            insulator(mb, V(xx, S.y + 4.0, GRADE + 3.0), 3.4, 0.2, 9)
            mb.cyl(V(xx, S.y + 4.0, GRADE + 6.5), V(xx, S.y - 1.0, GRADE + 6.6), 0.07, sides=6, mat="steel_galv")
            # current transformer
            mb.box((xx, S.y - 13.0, GRADE + 1.0), (0.7, 0.7, 2.0), mat="steel_structure")
            mb.cyl(V(xx, S.y - 13.0, GRADE + 2.0), V(xx, S.y - 13.0, GRADE + 4.6), 0.38, 0.32, sides=14, mat="transformer")
            # conductors: bus along y at z_bus
            mb.cyl(V(xx, S.y - 20.0, z_bus), V(xx, S.y + 4.0, z_bus), 0.09, sides=8, mat="steel_galv", caps=False)
            mb.cyl(V(xx, S.y - 6.0, GRADE + 7.6), V(xx, S.y - 6.0, z_bus), 0.05, sides=6, mat="steel_galv", caps=False)
            mb.cyl(V(xx, S.y - 13.0, GRADE + 4.6), V(xx, S.y - 13.0, z_bus), 0.05, sides=6, mat="steel_galv", caps=False)
        # gantry at the line end (y = S.y - 26)
        y_g = S.y - 26.0
        for sgn in (-1, 1):
            gx_ = x + sgn * 5.2
            for z0_, z1_ in ((0.0, 7.0), (7.0, 14.0)):
                gantry.cyl(V(gx_, y_g, GRADE + z0_), V(gx_, y_g, GRADE + z1_), 0.32 - 0.14 * z0_ / 14, 0.32 - 0.14 * z1_ / 14, sides=8, mat="steel_galv")
        for dz in (13.4, 14.3):
            gantry.cyl(V(x - 5.2, y_g, GRADE + dz), V(x + 5.2, y_g, GRADE + dz), 0.12, sides=4, mat="steel_galv", caps=False)
        for q in range(8):
            xa = x - 5.2 + q * 1.3
            gantry.cyl(V(xa, y_g, GRADE + 13.4), V(xa + 1.3, y_g, GRADE + 14.3), 0.05, sides=4, mat="steel_galv", caps=False)
        for dx in (-3.2, 0.0, 3.2):
            insulator(gantry, V(x + dx, y_g, GRADE + 11.2), 2.2, 0.13, 8)
    # bus ties along x at z_bus
    for k, dy in enumerate((-20.0, 4.0)):
        pass
    # control house, floodlight poles
    cb = MB()
    cb.box((S.x + 30.0, S.y + 24.0, GRADE + 2.5), (20.0, 8.0, 5.0), mat="cladding")
    cb.box((S.x + 30.0, S.y + 24.0, GRADE + 5.15), (20.4, 8.4, 0.3), mat="roof")
    for q in range(5):
        cb.box((S.x + 22.0 + q * 4.0, S.y + 19.9, GRADE + 3.0), (1.6, 0.06, 1.0), mat="window_warm")
    lamps = MB()
    for (lx, ly) in ((S.x - 44.0, S.y - 34.0), (S.x + 44.0, S.y - 34.0), (S.x - 44.0, S.y + 34.0), (S.x + 44.0, S.y + 34.0)):
        cb.cyl(V(lx, ly, GRADE), V(lx, ly, GRADE + 20.0), 0.28, 0.14, sides=8, mat="steel_galv")
        lamps.box((lx, ly, GRADE + 20.3), (1.4, 0.6, 0.35), mat="lamp_cool")
    # pylons and lines
    y_p = S.y - 2.0
    pylon_x = [S.x + 95.0 + 310.0 * i for i in range(4)] + [S.x - 130.0 - 310.0 * i for i in range(4)]
    east = [pylon_x[i] for i in range(4)]
    west = [pylon_x[4 + i] for i in range(4)]
    attach = {}
    for px_ in east + west:
        attach[px_] = lattice_pylon(pyl, V(px_, y_p, 0), 44.0, 8.0, 90.0)
    def wire_chain(xs_):
        for a, b in zip(xs_[:-1], xs_[1:]):
            for pa, pb in zip(attach[a][:6], attach[b][:6]):
                wires.tube(catenary(pa, pb, 5.0 + 0.012 * abs(b - a)), 0.035, 5, "wire")
            wires.tube(catenary(attach[a][6], attach[b][6], 4.0 + 0.012 * abs(b - a)), 0.02, 4, "wire")
    wire_chain(east)
    wire_chain(west[::-1] if west[0] < west[-1] else west)
    # spans from the first and last gantry to the nearest pylons
    for pa_x, g_x in ((east[0], xs[-1]), (west[0], xs[0])):
        for k, dx in enumerate((-3.2, 0.0, 3.2)):
            ga = V(g_x + dx, S.y - 26.0, GRADE + 11.0)
            pb_ = attach[pa_x][k * 2 if g_x == xs[-1] else k * 2]
            wires.tube(catenary(ga, pb_, 3.0, 4.0), 0.035, 5, "wire")
    return {"switchyard": mb.finish("site_switchyard", "exterior_kept", mats, smooth=True),
            "gantries": gantry.finish("site_gantries", "exterior_kept", mats, smooth=False),
            "yard_buildings": cb.finish("site_switchyard_buildings", "exterior_kept", mats),
            "lamps": lamps.finish("site_floodlights", "exterior_kept", mats, smooth=False),
            "pylons": pyl.finish("site_pylons", "exterior_kept", mats, smooth=False),
            "wires": wires.finish("site_lines", "exterior_kept", mats)}


def build_transformers(mats):
    """Main (generator step-up) and auxiliary transformers on the +y side of the turbine hall, with fire walls and oil pits."""
    tb = "site.turbine_building"
    cx, cy = PL(tb + ".center_xy")
    wid = PL(tb + ".width")
    try:
        gen_s = float(PL("turbine.train_center_s")["generator"])
    except Exception:  # noqa: BLE001
        gen_s = 34.0
    y0 = cy + wid / 2 + 16.0
    mb, bush, wall = MB(), MB(), MB()
    xs = [cx + gen_s - 20.0, cx + gen_s, cx + gen_s + 20.0]
    for x in xs:
        mb.box((x, y0, GRADE + 0.08), (15.0, 11.0, 0.16), mat="gravel")
        mb.box((x, y0, GRADE + 3.2), (11.0, 5.6, 6.0), mat="transformer")
        mb.box((x, y0, GRADE + 6.3), (11.4, 6.0, 0.3), mat="steel_structure")
        # radiator banks on the two long sides
        for sgn in (-1, 1):
            for k in range(14):
                mb.box((x - 5.0 + k * 0.78, y0 + sgn * 3.9, GRADE + 3.0), (0.12, 0.9, 4.6), mat="steel_clad")
            mb.box((x, y0 + sgn * 3.4, GRADE + 0.7), (11.0, 0.2, 0.3), mat="steel_structure")
        # conservator and bushings
        mb.cyl(V(x - 3.0, y0 - 1.2, GRADE + 8.0), V(x + 3.0, y0 - 1.2, GRADE + 8.0), 0.9, 0.9, sides=16, mat="transformer")
        for k in range(3):
            insulator(bush, V(x - 3.5 + k * 3.5, y0 + 1.2, GRADE + 6.45), 5.2, 0.26, 12)
            insulator(bush, V(x - 3.5 + k * 3.5, y0 - 1.0, GRADE + 6.45), 2.4, 0.2, 6)
        # fire wall to the next unit
        wall.box((x + 10.0, y0, GRADE + 5.0), (0.5, 12.0, 10.0), mat="concrete")
    wall.box((xs[0] - 10.0, y0, GRADE + 5.0), (0.5, 12.0, 10.0), mat="concrete")
    wall.box((xs[1], y0 + 6.2, GRADE + 5.0), (62.0, 0.5, 10.0), mat="concrete")
    # auxiliary transformers
    for x in (cx - 12.0, cx + 2.0, cx + 16.0):
        mb.box((x, cy + wid / 2 + 8.0, GRADE + 1.8), (5.0, 3.2, 3.6), mat="transformer")
        for k in range(3):
            insulator(bush, V(x - 1.5 + k * 1.5, cy + wid / 2 + 8.0, GRADE + 3.6), 1.6, 0.14, 5)
    return {"transformers": mb.finish("site_transformers", "exterior_kept", mats),
            "bushings": bush.finish("site_bushings", "exterior_kept", mats),
            "firewalls": wall.finish("site_firewalls", "exterior_kept", mats, smooth=False)}


def build_lamp_posts(mats):
    pole, head = MB(), MB()
    pts = []
    def along(a, b, step=40.0):
        a, b = V(*a, 0), V(*b, 0)
        n = max(1, int((b - a).length // step))
        return [a.lerp(b, i / n) for i in range(n + 1)]
    pts += along((GATE_X + 5.0, -325.0), (GATE_X + 5.0, -108.0))
    pts += along((-82.0, -102.0), (197.0, -102.0)) + along((197.0, -102.0), (197.0, 63.0)) + along((197.0, 63.0), (-82.0, 63.0))
    pts += along((-80.0, -277.0), (95.0, -277.0), 25.0)
    for p in pts:
        pole.cyl(V(p.x, p.y, GRADE), V(p.x, p.y, GRADE + 10.0), 0.17, 0.1, sides=8, mat="steel_galv")
        pole.cyl(V(p.x, p.y, GRADE + 9.9), V(p.x - 1.6, p.y, GRADE + 10.3), 0.05, sides=6, mat="steel_galv")
        head.box((p.x - 1.6, p.y, GRADE + 10.2), (0.9, 0.35, 0.12), mat="lamp")
    n_lights = 0
    for k, p in enumerate(pts):
        if k % 2:
            continue
        ld = bpy.data.lights.new(f"site_lamp_{k}", "SPOT")
        ld.energy = p_("lamps.power_w", 9000.0, "power of a lamp post spot light (W)")
        ld.color = L3.hex_lin("#FFC890")
        ld.spot_size = math.radians(140.0)
        ld.spot_blend = 0.6
        ld.shadow_soft_size = 0.3
        lo = bpy.data.objects.new(f"site_lamp_{k}", ld)
        lo.location = (p.x - 1.6, p.y, GRADE + 10.1)
        lo.rotation_euler = (0, 0, 0)  # points down (-Z)
        coll(MODULE, "exterior_kept").objects.link(lo)
        n_lights += 1
    return {"poles": pole.finish("site_lamp_poles", "exterior_kept", mats), "lamp_heads": head.finish("site_lamp_heads", "exterior_kept", mats, smooth=False)}


P_STREET_X = 150.0


def build_trees(mats):
    """Roadside trees and hedges outside the south fence (foreground depth of the street view)."""
    rng = np.random.default_rng(21)
    mb, tr = MB(), MB()
    mats["foliage"] = mat_ground("site_foliage", "#16231A", "#223020", 0.3, 40.0, 0.92, 0.5)
    xs = list(np.arange(-420.0, 900.0, 26.0))
    for x in xs:
        if P_STREET_X - 45.0 < x < P_STREET_X + 45.0 or rng.random() < 0.35:
            continue
        y = -318.0 + rng.uniform(-4.0, 8.0)
        h = rng.uniform(9.0, 17.0)
        w = h * rng.uniform(0.35, 0.55)
        tr.cyl(V(x, y, GRADE - 0.3), V(x, y, GRADE + h * 0.45), 0.35, 0.18, sides=8, mat="earth")
        for k in range(5):
            r = w * rng.uniform(0.55, 0.9)
            c = V(x + rng.uniform(-w * 0.5, w * 0.5), y + rng.uniform(-w * 0.4, w * 0.4), GRADE + h * rng.uniform(0.5, 0.85))
            res = bmesh.ops.create_icosphere(mb.bm, subdivisions=3, radius=1.0)
            mi = mb.mi("foliage")
            sq = (r, r, r * rng.uniform(0.9, 1.3))
            ph = rng.uniform(0, 100, 3)
            for v in res["verts"]:
                d = v.co.copy()
                f = 1.0 + 0.28 * math.sin(d.x * 3.1 + ph[0]) * math.sin(d.y * 2.7 + ph[1]) + 0.18 * math.sin(d.z * 4.3 + d.x * 2 + ph[2])
                v.co = Vector((c.x + d.x * sq[0] * f, c.y + d.y * sq[1] * f, c.z + d.z * sq[2] * f))
            for f_ in mb.bm.faces:
                if all(v in res["verts"] for v in f_.verts):
                    f_.material_index = mi
    return {"trees": mb.finish("site_trees", "exterior_kept", mats), "trunks": tr.finish("site_trunks", "exterior_kept", mats)}


def build_street_lamps(mats):
    """Public road lighting along the south road, with real lights where the street view sees them."""
    pole, head = MB(), MB()
    k = 0
    for x in np.arange(-480.0, 900.0, 48.0):
        y = -321.5
        pole.cyl(V(x, y, GRADE), V(x, y, GRADE + 9.0), 0.16, 0.1, sides=8, mat="steel_galv")
        pole.cyl(V(x, y, GRADE + 8.9), V(x, y - 2.2, GRADE + 9.3), 0.05, sides=6, mat="steel_galv")
        head.box((x, y - 2.4, GRADE + 9.25), (1.1, 0.4, 0.12), mat="lamp")
        if -60.0 < x < 330.0:
            ld = bpy.data.lights.new(f"site_street_{k}", "SPOT")
            ld.energy = p_("lamps.street_power_w", 9000.0, "power of a public road lamp (W)")
            ld.color = L3.hex_lin("#FFC890")
            ld.spot_size = math.radians(140.0)
            ld.spot_blend = 0.6
            ld.shadow_soft_size = 0.3
            lo = bpy.data.objects.new(f"site_street_{k}", ld)
            lo.location = (x, y - 2.4, GRADE + 9.15)
            coll(MODULE, "exterior_kept").objects.link(lo)
        k += 1
    return {"street_poles": pole.finish("site_street_poles", "exterior_kept", mats), "street_heads": head.finish("site_street_heads", "exterior_kept", mats, smooth=False)}


def build_treeline(mats, T):
    """Low soft distant terrain: two smooth hill bands (the far one higher) with a thin tree line on the near one.
    The material fades toward the horizon color with distance (atmospheric perspective)."""
    rng = np.random.default_rng(9)
    mb = MB()
    n = 540
    bands = [(1350.0, 1650.0, 2000.0, 18.0, 1, 0), (1900.0, 2400.0, 3100.0, 48.0, 2, 1)]
    for r0, rp, r1, hmax, k, trees in bands:
        ts = np.linspace(0.0, 1.0, 11)
        rows = []
        for i in range(n):
            a = 2 * math.pi * i / n
            amp = 0.55 + 0.45 * math.sin(a * (2 + k) + 1.7 * k) * math.sin(a * 3 - k)
            row = []
            for t in ts:
                r = r0 + (r1 - r0) * t
                prof = math.sin(math.pi * t) ** 1.6
                x, y = PLANT_MID.x + r * math.cos(a), PLANT_MID.y + r * math.sin(a)
                g = GRADE + float(relief(np.array(x), np.array(y)))
                z = g + hmax * amp * prof - (1.0 if t in (0.0, 1.0) else 0.0)
                if trees and 0.35 < t < 0.75:  # thin tree line on the crest
                    z += 3.0 * (0.5 + 0.5 * math.sin(a * 260 + 3 * math.sin(a * 41))) * (0.6 + 0.4 * math.sin(a * 97))
                row.append(mb.v((x, y, z)))
            rows.append(row)
        for i in range(n):
            a, b = rows[i], rows[(i + 1) % n]
            for q in range(len(ts) - 1):
                mb.quad(a[q], b[q], b[q + 1], a[q + 1], "distant")
    return mb.finish("site_distant_hills", "exterior_kept", mats, smooth=True)


def build_paths(mats, G):
    """Inner fence track and two gravel service tracks (aerial readability, subtle)."""
    mb = MB()
    x0, x1, y0, y1 = FENCE_BOX
    inset = 7.0
    ring = [V(x0 + inset, y0 + inset, 0), V(x1 - inset, y0 + inset, 0), V(x1 - inset, y1 - inset, 0), V(x0 + inset, y1 - inset, 0), V(x0 + inset, y0 + inset, 0)]
    ribbon(mb, smooth_poly(ring, 12.0, 2.0), 4.0, GRADE + 0.022, "gravel")
    for pts in ([(200.0, -45.0, 0), (405.0, -45.0, 0), (428.0, 130.0, 0)], [(-130.0, 120.0, 0), (-40.0, 120.0, 0), (-40.0, 66.0, 0)]):
        ribbon(mb, smooth_poly([V(*p) for p in pts], 14.0, 2.0), 3.2, GRADE + 0.022, "gravel")
    return {"paths": mb.finish("site_tracks", "exterior_kept", mats, smooth=False)}


def build_placeholders(mats):
    """Stills only: containment and turbine hall masses (cylinder + dome, box) and the other buildings of the island."""
    cr = PL("containment.inner_radius") + PL("containment.wall_thickness")
    spring = PL("containment.springline_z")
    mb = MB()
    cyl_h = spring - GRADE
    mb.cyl(V(0, 0, GRADE), V(0, 0, spring), cr, cr, sides=96, mat="concrete", caps=False)
    n_d = 24
    prev = None
    rings = []
    for k in range(n_d + 1):
        a = (math.pi / 2) * k / n_d
        r, z = cr * math.cos(a), spring + cr * math.sin(a)
        rings.append([mb.v((r * math.cos(2 * math.pi * i / 96), r * math.sin(2 * math.pi * i / 96), z)) for i in range(96)] if r > 0.01 else [mb.v((0, 0, z))])
    for k in range(n_d):
        for i in range(96):
            i2 = (i + 1) % 96
            if len(rings[k + 1]) == 1:
                mb.tri(rings[k][i], rings[k][i2], rings[k + 1][0], "concrete")
            else:
                mb.quad(rings[k][i], rings[k][i2], rings[k + 1][i2], rings[k + 1][i], "concrete")
    tb = "site.turbine_building"
    cx, cy = PL(tb + ".center_xy")
    L, W, H = PL(tb + ".length"), PL(tb + ".width"), PL(tb + ".height_above_grade")
    hall = MB()
    hall.box((cx, cy, GRADE + H / 2), (L, W, H), mat="cladding")
    hall.box((cx, cy, GRADE + H + 0.4), (L + 0.6, W + 0.6, 0.8), mat="roof")
    for k in range(22):
        hall.box((cx - L / 2 + 4.0 + k * (L - 8.0) / 21, cy - W / 2 - 0.05, GRADE + 20.0), (2.2, 0.06, 2.4), mat="window_warm")
        hall.box((cx - L / 2 + 4.0 + k * (L - 8.0) / 21, cy - W / 2 - 0.05, GRADE + 27.0), (2.2, 0.06, 2.0), mat="window_warm")
    oth = MB()
    for b in PL("site.other_buildings"):
        oth.box(((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, GRADE + b["h"] / 2), (b["x1"] - b["x0"], b["y1"] - b["y0"], b["h"]), mat="concrete")
    return [mb.finish("ph_containment", "placeholder", mats), hall.finish("ph_turbine_hall", "placeholder", mats, smooth=False),
            oth.finish("ph_other", "placeholder", mats, smooth=False)]


if (__name__ == "__main__" or "-P" in sys.argv) and not os.environ.get("PWR_NO_MAIN"):
    main()
