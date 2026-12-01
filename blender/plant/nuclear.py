"""Nuclear island of the whole-plant film: reactor building, 4 loops, SG secondary side, fuel and tube inserts,
steam and feedwater lines, auxiliary buildings. Blender's Python.

Standalone:
  blender -b --factory-startup -P blender/plant/nuclear.py -- --still NAME [--preview] [--no-render]
Stills: exterior, cutaway, sg_secondary, fuel, handoff1, steam_line (out/stills/nuclear_NAME.png).
Module contract (spec/plant.md): build(mats) -> {"paths": {...}, "points": {...}} on a scene that holds build_loop.build_scene().
Values come from data/plant.json and data/geometry.json at run time; own values live in params_nuclear.json.
"""
import json
import math
import os
import random
import sys
import time

os.environ["PWR_NO_MAIN"] = "1"  # build_loop must not run its own main()
import bmesh  # noqa: E402
import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import lib3d as L3  # noqa: E402
import build_loop as BL  # noqa: E402
from common import G, PL, coll, put, arg, temp_color_lin  # noqa: E402
from lib3d import hex_lin, principled, smooth_sharp, tube_bm, revolve_bm, resample_uniform, fillet_polyline  # noqa: E402

MOD = "nuclear"
Z_AXIS = Vector((0, 0, 1))
Q = L3.Params(os.path.join(HERE, "params_nuclear.json"))
PREVIEW = "--preview" in C.ARGS
EXT = C.PLANT["exterior"]

# ---------------------------------------------------------------------------
# Constants (run time values)
# ---------------------------------------------------------------------------
GRADE_Z = PL("site.grade_z")
CONT_RI = PL("containment.inner_radius")
CONT_T = PL("containment.wall_thickness")
CONT_RO = CONT_RI + CONT_T
LINER_T = PL("containment.liner_thickness")
BASE_TOP = PL("containment.basemat_top_z")
BASE_T = PL("containment.basemat_thickness")
Z_SPRING = PL("containment.springline_z")
DOME_RI = PL("containment.dome_inner_radius")
DOME_T = PL("containment.dome_thickness")
DECK_Z = PL("containment.operating_deck_z")
CUT_AZ0 = Q("cut.containment_az0", -140.0, "removable sector of the shell, 120 deg around the south overview azimuth -80")
CUT_AZ1 = Q("cut.containment_az1", -20.0, "removable sector of the shell")
LOOP_AZ = [0.0, 90.0, 180.0, 270.0]
SG_C = BL.SG_C
ELL, NRM = BL.ELL, BL.NRM
TUBE_OD, TUBE_R = BL.TUBE_OD, BL.TUBE_OD / 2


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# Mesh builder helpers
# ---------------------------------------------------------------------------
class Mesh:
    """One bmesh, several materials: add primitives, then finish() into an object of a (module, part) collection."""

    def __init__(self, name, mats):
        self.name, self.mats, self.bm = name, mats, bmesh.new()

    def _tag(self, n0, mat):
        self.bm.faces.ensure_lookup_table()
        for f in self.bm.faces[n0:]:
            f.material_index = mat

    def box(self, center, size, mat=0, rot_z=0.0):
        n0 = len(self.bm.faces)
        m = Matrix.Translation(center) @ Matrix.Rotation(math.radians(rot_z), 4, "Z") @ Matrix.Diagonal((size[0], size[1], size[2], 1))
        bmesh.ops.create_cube(self.bm, size=1.0, matrix=m)
        self._tag(n0, mat)

    def box_xyz(self, x0, x1, y0, y1, z0, z1, mat=0):
        self.box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0), mat)

    def revolve(self, prof, seg=48, origin=(0, 0, 0), mat=0, ax=None, phase=0.31):
        """phase 0.31: vertices never lie exactly on a cutting plane (the exact boolean dislikes that)."""
        n0 = len(self.bm.faces)
        if ax is None:
            revolve_bm(self.bm, prof, seg, origin=Vector(origin), phase=phase)
        else:
            revolve_bm(self.bm, prof, seg, phase=phase, **L3.axis_frame(origin, ax))
        self._tag(n0, mat)

    def cyl(self, origin, r, h, seg=32, mat=0, ax=None, cap=True):
        """Cylinder of radius r and length h starting at origin along ax (default z)."""
        self.revolve([(0, 0), (r, 0), (r, h), (0, h)], seg, origin, mat, ax if ax is not None else (0, 0, 1))

    def tube(self, pts, r, sides=16, mat=0):
        n0 = len(self.bm.faces)
        tube_bm(self.bm, [Vector(p) for p in pts], r, sides)
        self._tag(n0, mat)

    def poly_prism(self, poly, z0, z1, mat=0):
        n0 = len(self.bm.faces)
        bot = [self.bm.verts.new((x, y, z0)) for x, y in poly]
        top = [self.bm.verts.new((x, y, z1)) for x, y in poly]
        self.bm.faces.new(list(reversed(bot)))
        self.bm.faces.new(top)
        for i in range(len(poly)):
            j = (i + 1) % len(poly)
            self.bm.faces.new((bot[i], bot[j], top[j], top[i]))
        self._tag(n0, mat)

    def sector_ring(self, r0, r1, a0, a1, z0, z1, mat=0, steps=None):
        """Annular sector (angles in degrees, counter clockwise), prism between z0 and z1."""
        n = steps or max(2, int(abs(a1 - a0) / 3))
        n0 = len(self.bm.faces)
        pts = [math.radians(a0 + (a1 - a0) * i / n) for i in range(n + 1)]
        ob_ = [[self.bm.verts.new((r1 * math.cos(a), r1 * math.sin(a), z)) for a in pts] for z in (z0, z1)]
        ib_ = [[self.bm.verts.new((r0 * math.cos(a), r0 * math.sin(a), z)) for a in pts] for z in (z0, z1)]
        for i in range(n):
            self.bm.faces.new((ob_[0][i], ob_[0][i + 1], ob_[1][i + 1], ob_[1][i]))
            self.bm.faces.new((ib_[0][i + 1], ib_[0][i], ib_[1][i], ib_[1][i + 1]))
            self.bm.faces.new((ob_[1][i], ob_[1][i + 1], ib_[1][i + 1], ib_[1][i]))
            self.bm.faces.new((ob_[0][i + 1], ob_[0][i], ib_[0][i], ib_[0][i + 1]))
        self.bm.faces.new((ob_[0][0], ob_[1][0], ib_[1][0], ib_[0][0]))
        self.bm.faces.new((ob_[1][n], ob_[0][n], ib_[0][n], ib_[1][n]))
        self._tag(n0, mat)

    def finish(self, part, smooth=True, bevel=0.0, sharp=35, bevel_seg=2):
        ob = L3.obj_from_bm(self.name, self.bm)
        for m in self.mats:
            ob.data.materials.append(m)
        if smooth:
            smooth_sharp(ob, sharp)
        if bevel > 0:
            b = ob.modifiers.new("bevel", "BEVEL")
            b.width, b.segments = bevel, bevel_seg
            b.limit_method = "ANGLE"
            b.angle_limit = math.radians(sharp)
        if part:
            put(ob, MOD, part)
        return ob


def rot_z_matrix(deg):
    return Matrix.Rotation(math.radians(deg), 4, "Z")


def rotated(p, deg):
    a = math.radians(deg)
    return Vector((p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a), p[2]))


def link_dup(ob, deg, name, part):
    """Linked duplicate (shared mesh) rotated about the vertical axis through the origin."""
    d = ob.copy()
    d.name = name
    d.rotation_euler = (0, 0, math.radians(deg))
    bpy.context.scene.collection.objects.link(d)
    for m in ob.modifiers:
        pass
    put(d, MOD, part)
    return d


def solid(name, prof, seg, mat, part, origin=(0, 0, 0), bevel=0.0, ax=None):
    m = Mesh(name, [mat])
    m.revolve(prof, seg, origin, 0, ax)
    return m.finish(part, bevel=bevel)


def arc_pts(cz, rad, a0, a1, n):
    return L3.arc(cz, rad, a0, a1, n)


def own_materials(mats):
    """Materials of this module (names are prefixed, shared ones are never redefined)."""
    m = {}
    base = EXT["concrete"]
    cc = C.concrete("nuc_concrete", base, scale=0.05)
    # construction joints every few meters (horizontal lines), subtle
    nt = cc.node_tree
    n, ln = nt.nodes, nt.links
    bsdf = n["Principled BSDF"]
    src = bsdf.inputs["Base Color"].links[0].from_node
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    ln.new(tc.outputs["Object"], sep.inputs[0])
    div = n.new("ShaderNodeMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = Q("concrete.joint_spacing", 3.3, "horizontal construction joint spacing (m)")
    ln.new(sep.outputs["Z"], div.inputs[0])
    fr = n.new("ShaderNodeMath"); fr.operation = "FRACT"
    ln.new(div.outputs[0], fr.inputs[0])
    ab = n.new("ShaderNodeMath"); ab.operation = "LESS_THAN"; ab.inputs[1].default_value = 0.012
    ln.new(fr.outputs[0], ab.inputs[0])
    mx = n.new("ShaderNodeMix"); mx.data_type = "RGBA"
    ln.new(ab.outputs[0], mx.inputs["Factor"])
    ln.new(src.outputs[0], mx.inputs["A"])
    mx.inputs["B"].default_value = (*[c * 0.55 for c in hex_lin(base)], 1)
    ln.new(mx.outputs["Result"], bsdf.inputs["Base Color"])
    m["concrete"] = cc
    m["floor"] = C.concrete("nuc_floor", "#45494F", scale=0.05)
    m["liner"] = principled("nuc_liner", C.P("steel_clad"), 0.8, 0.4)
    m["paint_red"] = principled("nuc_red", "#9A2B25", 0.0, 0.5)
    m["rubber"] = principled("nuc_dark", "#14181D", 0.0, 0.85)
    m["glass_dark"] = principled("nuc_glass", "#0B1118", 0.0, 0.1)
    m["aviation"] = C.emission("nuc_aviation", EXT["aviation_light"], 40.0)
    m["pipe_paint"] = principled("nuc_pipe", "#4A525C", 0.7, 0.45)
    m["insul"] = principled("nuc_insul", "#9AA1A8", 0.6, 0.4)
    m["plate"] = principled("nuc_plate", "#262B32", 0.5, 0.55)
    m["frame"] = principled("nuc_frame", "#6A727D", 0.7, 0.5)
    m["insul"] = principled("nuc_insul", "#8A9199", 0.7, 0.42)
    m["bundle_black"] = principled("nuc_bundle_black", "#090B0F", 0.0, 0.8)
    m["bundle_black"].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0
    m["bubble"] = bubble_material()
    m["water"] = principled("nuc_water", "#9FB6C8", 0.0, 0.05)
    m["water"].node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.16
    return m


# ---------------------------------------------------------------------------
# Small architectural helpers: stairs, railings, bolts
# ---------------------------------------------------------------------------
def railing(m, pts, mat_post, h=1.1, post_step=1.6, r=0.025):
    """Handrail along the polyline pts (world points at floor level): posts, top rail, mid rail."""
    for a, b in zip(pts, pts[1:]):
        a, b = Vector(a), Vector(b)
        n = max(1, int(round((b - a).length / post_step)))
        for k in range(n + 1):
            m.cyl(a.lerp(b, k / n), r, h, 8, mat_post)
        for hh in (h, h * 0.5):
            m.tube([a + Vector((0, 0, hh)), b + Vector((0, 0, hh))], r * 0.9, 8, mat_post)


def stair(m, start, direction, width, rise, run, steps, mat):
    """Steps going up along `direction` (horizontal); start = bottom of the first tread, centered across the width."""
    d = Vector(direction).normalized()
    t = Vector((-d.y, d.x, 0))
    ang = math.degrees(math.atan2(d.y, d.x))
    for k in range(steps):
        c = Vector(start) + d * (run * (k + 0.5)) + Vector((0, 0, rise * (k + 1)))
        m.box(c - Vector((0, 0, 0.03)), (run, width, 0.06), mat, ang)
    for s in (-1, 1):
        p0 = Vector(start) + t * (s * width / 2) + Vector((0, 0, 0.1))
        m.tube([p0, p0 + d * (run * steps) + Vector((0, 0, rise * steps))], 0.07, 6, mat)


def bolt_ring(m, origin, ax, r_ring, n, r_bolt, h, mat):
    ax = Vector(ax).normalized()
    e1 = Z_AXIS if abs(ax.z) < 0.9 else Vector((1, 0, 0))
    e1 = (e1 - ax * e1.dot(ax)).normalized()
    e2 = ax.cross(e1)
    for k in range(n):
        a = 2 * math.pi * k / n
        m.cyl(Vector(origin) + (e1 * math.cos(a) + e2 * math.sin(a)) * r_ring, r_bolt, h, 6, mat, ax)


# ---------------------------------------------------------------------------
# Reactor building
# ---------------------------------------------------------------------------
def wedge():
    return L3.wedge_cut("cont_wedge", CUT_AZ0, CUT_AZ1, -60.0, 140.0, reach=120.0)


def build_containment(mats, om):
    z_b = BASE_TOP
    r_do = DOME_RI + DOME_T
    a1 = math.degrees(math.asin(2.0 / r_do))
    outer = [(CONT_RO, z_b), (CONT_RO, Z_SPRING + 0.5)] + arc_pts(Z_SPRING, r_do, a1, 90, 48)
    inner = arc_pts(Z_SPRING, DOME_RI, 90, 0, 48) + [(CONT_RI, z_b)]
    concrete = L3.revolve("cont_shell", outer + inner, 192)
    liner_t = Q("containment.liner_visual_thickness", 0.04, "steel liner drawn thicker than the real 6 mm so it reads in the cut faces")
    lo = arc_pts(Z_SPRING, DOME_RI, 0, 90, 48)
    li = arc_pts(Z_SPRING, DOME_RI - liner_t, 90, 0, 48)
    liner = L3.revolve("cont_liner", [(CONT_RI, z_b + 0.01)] + lo + li + [(CONT_RI - liner_t, z_b + 0.01)], 192)
    for nm, ob, ms in (("shell", concrete, [om["concrete"], mats["cut"], om["concrete"]]),
                       ("liner", liner, [om["liner"], om["liner"], om["liner"]])):
        rem = ob.copy()
        rem.data = ob.data.copy()
        bpy.context.scene.collection.objects.link(rem)
        w = wedge()
        L3.apply_bool(ob, [w], "DIFFERENCE")
        L3.apply_bool(rem, [w], "INTERSECT")
        bpy.data.objects.remove(w.obj)
        ob.name, rem.name = f"cont_{nm}_kept", f"cont_{nm}_sector"
        for o in (ob, rem):
            w2 = wedge()
            L3.finish_mesh(o, ms, [w2], None, bevel=0.0)
            bpy.data.objects.remove(w2.obj)
        put(ob, MOD, "exterior_kept")
        put(rem, MOD, "exterior_removable")

    bm = Mesh("basemat", [om["floor"]])
    bm.revolve([(0, BASE_TOP - BASE_T), (CONT_RO + 4.0, BASE_TOP - BASE_T), (CONT_RO + 4.0, BASE_TOP), (0, BASE_TOP)], 128)
    bm.finish("exterior_kept")

    for az in Q("buttress.azimuths", [-100.0, 20.0, 140.0], "tendon buttress azimuths (3, 120 deg apart)"):
        u, t = L3.radial(az), L3.tangential(az)
        mb = Mesh(f"buttress_{int(az)}", [om["concrete"]])
        w = Q("buttress.half_width", 1.9, "buttress half width")
        for r0, r1, w_, z0, z1 in ((CONT_RO - 0.3, CONT_RO + 1.7, w, GRADE_Z - 3.0, Z_SPRING + 0.8),
                                   (CONT_RO - 0.3, CONT_RO + 1.0, w * 0.82, Z_SPRING + 0.8, Z_SPRING + 2.4)):
            poly = [(u * r + t * s * w_) for r, s in ((r0, -1), (r1, -1), (r1, 1), (r0, 1))]
            mb.poly_prism([(p.x, p.y) for p in poly], z0, z1)
        mb.finish("exterior_removable" if CUT_AZ0 < az < CUT_AZ1 else "exterior_kept", bevel=0.12, bevel_seg=2)

    top_z = Z_SPRING + r_do
    mm = Mesh("dome_mast", [mats["steel_structure"], om["aviation"]])
    mm.cyl((0, 0, top_z - 0.1), 0.04, 5.5, 8, 0)
    mm.revolve([(0, 0), (0.22, 0), (0.22, 0.4), (0, 0.45)], 16, (0, 0, top_z + 5.2), 1)
    mm.finish("exterior_kept")


def build_hatch_and_airlock(mats, om):
    """Equipment hatch (steel barrel, bolted cover, platform, stair, railing) and personnel airlock: removable sector."""
    az_h = Q("hatch.azimuth", -62.0, "equipment hatch azimuth, inside the removable sector")
    z_h = Q("hatch.center_z", 6.0, "equipment hatch axis height (operating deck level)")
    u, t = L3.radial(az_h), L3.tangential(az_h)
    st, ss, cc = mats["steel_structure"], mats["steel_clad"], om["concrete"]
    r0 = CONT_RO
    U3 = Vector((u.x, u.y, 0))
    m = Mesh("equipment_hatch", [cc, ss, st])
    ax = (u.x, u.y, 0)
    zc = Vector((0, 0, z_h))
    m.cyl(U3 * (r0 - 0.5) + zc, 4.5, 1.3, 64, 0, ax)
    m.cyl(U3 * (r0 + 0.7) + zc, 3.6, 2.3, 64, 1, ax)
    m.cyl(U3 * (r0 + 0.75) + zc, 4.0, 0.35, 64, 2, ax)
    m.cyl(U3 * (r0 + 2.95) + zc, 4.0, 0.4, 64, 2, ax)
    m.revolve([(0, 0), (3.6, 0), (3.2, 0.5), (2.2, 0.85), (0, 0.95)], 64, U3 * (r0 + 3.3) + zc, 1, ax)
    bolt_ring(m, U3 * (r0 + 2.95) + zc, ax, 3.78, 44, 0.06, 0.55, 2)
    z_p = z_h - 4.35
    c = U3 * (r0 + 3.4)
    m.box((c.x, c.y, z_p), (6.0, 9.0, 0.12), 2, az_h)
    for s in (-1, 1):
        m.cyl(Vector((c.x, c.y, GRADE_Z)) + t * (s * 4.2) + u * 2.6, 0.12, z_p - GRADE_Z, 8, 2)
    base = Vector((c.x, c.y, z_p))
    railing(m, [base + u * 2.9 - t * 4.5, base + u * 2.9 + t * 4.5, base - u * 0.0 + t * 4.5], 2)
    railing(m, [base + u * 2.9 - t * 4.5, base - u * 0.0 - t * 4.5], 2)
    n_st = 24
    stair(m, Vector((c.x, c.y, GRADE_Z)) + u * 1.5 + t * 4.95, t, 1.3, (z_p - GRADE_Z) / n_st, 0.3, n_st, 2)
    m.finish("exterior_removable", bevel=0.02)

    az_a = Q("airlock.azimuth", -122.0, "personnel airlock azimuth, inside the removable sector")
    ua = L3.radial(az_a)
    UA, ta = Vector((ua.x, ua.y, 0)), L3.tangential(az_a)
    axa = (ua.x, ua.y, 0)
    ma = Mesh("personnel_airlock", [cc, ss, st])
    base = UA * (r0 - 0.4) + Vector((0, 0, GRADE_Z + 3.2))
    ma.cyl(base, 2.5, 1.2, 48, 0, axa)
    ma.cyl(base + UA * 0.9, 1.65, 3.6, 48, 1, axa)
    ma.revolve([(0, 0), (1.65, 0), (1.3, 0.35), (0, 0.5)], 48, base + UA * 4.5, 1, axa)
    for k in (0.9, 4.3):
        ma.cyl(base + UA * k, 1.82, 0.22, 48, 2, axa)
    ma.cyl(base + UA * 3.0 + ta * 1.55, 0.75, 0.3, 32, 2, (ta.x, ta.y, 0))
    ma.box(UA * (r0 + 3.0) + Vector((0, 0, GRADE_Z + 0.9)) + ta * 2.5, (3.2, 2.0, 0.12), 2, az_a)
    stair(ma, UA * (r0 + 3.0) + Vector((0, 0, GRADE_Z)) + ta * 4.1 - UA * 0.0, ta, 1.0, 0.9 / 5, 0.3, 5, 2)
    ma.finish("exterior_removable", bevel=0.02)


# ---------------------------------------------------------------------------
# Loops 2, 3, 4 (uncut), supports, pressurizer, deck, compartment walls
# ---------------------------------------------------------------------------
def simple_sg(mats):
    cz = BL.SG_Z_TS0
    z_cyl = BL.SG_Z_TOP - BL.SG_R_UP
    r_noz = PL("sg_secondary.steam_outlet_nozzle_id") / 2 + 0.16
    top = BL.SG_Z_TOP + 0.55
    prof = arc_pts(cz, BL.SG_R_HEAD_OUT, -90, 0, 32) + [
        (BL.SG_R_HEAD_OUT, BL.SG_Z_TS1), (BL.SG_R_LOW + 0.03, BL.SG_Z_TS1), (BL.SG_R_LOW + 0.03, BL.SG_Z_TS1 + 0.1),
        (BL.SG_R_LOW, BL.SG_Z_TS1 + 0.1), (BL.SG_R_LOW, BL.SG_Z_CONE0), (BL.SG_R_UP, BL.SG_Z_CONE1), (BL.SG_R_UP, z_cyl)] \
        + arc_pts(z_cyl, BL.SG_R_UP, 0, 90 - math.degrees(math.asin(r_noz / BL.SG_R_UP)), 40)[1:] \
        + [(r_noz, top), (0, top)]
    m = Mesh("sg_simple", [mats["steel_dark"], mats["steel_clad"]])
    m.revolve(prof, 128, SG_C, 0)
    z_fw = PL("sg_secondary.feedring_z")
    m.cyl(Vector((SG_C.x, SG_C.y, z_fw)) + NRM * (BL.SG_R_UP - 0.4), PL("sg_secondary.feedwater_nozzle_id") / 2 + 0.13, 1.3, 32, 0, (NRM.x, NRM.y, 0))
    for zz, ang in ((5.0, 100.0), (6.2, 200.0)):
        d = L3.radial(ang)
        m.cyl(Vector((SG_C.x, SG_C.y, zz)) + d * (BL.SG_R_LOW - 0.1), 0.26, 0.4, 24, 1, (d.x, d.y, 0))
    return m.finish(None, bevel=0.012)


def simple_pump(mats):
    c = BL.PUMP_C
    z0, zc = BL.PUMP_Z_SUCTION, BL.PUMP_ZC
    r_n = G("pump.suction_id") / 2 + 0.11
    R, H = BL.PUMP_R_CASING, 0.9
    a_n = math.acos(r_n / R)
    z_b = zc - H * math.sin(a_n)
    z_collar = zc + H * math.sin(a_n) + 0.45
    ell = [(R * math.cos(-a_n + 2 * a_n * i / 40), zc + H * math.sin(-a_n + 2 * a_n * i / 40)) for i in range(1, 41)]
    m = Mesh("pump_simple", [mats["steel_dark"], mats["internals"]])
    m.revolve([(0, z0), (r_n + 0.13, z0), (r_n + 0.13, z0 + 0.14), (r_n, z0 + 0.14), (r_n, z_b)] + ell + [(r_n, z_collar), (0, z_collar)], 96,
              (c.x, c.y, 0), 0)
    z_s1 = z_collar + 1.55
    for k in range(4):
        a = math.radians(45 + 90 * k)
        m.cyl((c.x + 0.62 * math.cos(a), c.y + 0.62 * math.sin(a), z_collar - 0.02), 0.11, 1.57, 16, 1)
    r_m, z_top = 0.98, z0 + BL.PUMP_H
    z_f1, z_m1 = z_s1 + 0.95, z0 + BL.PUMP_H - 0.75
    prof = [(0.0, z_s1 - 0.04), (r_m * 0.8, z_s1 - 0.04), (r_m * 0.8, z_s1), (r_m * 0.9, z_s1 + 0.05), (r_m * 0.9, z_f1),
            (r_m * 0.78, z_f1 + 0.05), (r_m * 0.78, z_f1 + 0.2), (r_m, z_f1 + 0.2)]
    nr, zz = 8, z_f1 + 0.2
    span = z_m1 - zz
    for i in range(nr):
        za = zz + span * i / nr
        prof += [(r_m, za + 0.02), (r_m + 0.045, za + 0.05), (r_m + 0.045, za + span / nr * 0.55), (r_m, za + span / nr * 0.62)]
    prof += [(r_m, z_m1), (r_m * 0.62, z_m1 + 0.06), (r_m * 0.62, z_top - 0.12), (r_m * 0.5, z_top), (0.0, z_top)]
    m.revolve(prof, 96, (c.x, c.y, 0), 0)
    return m.finish(None, bevel=0.01)


def simple_pipes(mats):
    m = Mesh("loop_pipes", [mats["steel_dark"]])
    disch = (Vector(BL.COLD[0]) - Vector((BL.PUMP_C.x, BL.PUMP_C.y, BL.COLD[0][2]))).normalized()
    for pts, br, ro in ((BL.HOT, G("piping.hot_leg_bend_radius"), BL.HOT_RO), (BL.CROSS, G("piping.crossover_leg_bend_radius"), BL.CROSS_RO),
                        (BL.COLD, G("piping.cold_leg_bend_radius"), BL.COLD_RO)):
        p, _ = fillet_polyline(pts, br, 0.08)
        m.tube(p, ro, 40, 0)
    d0 = Vector((BL.PUMP_C.x, BL.PUMP_C.y, BL.PUMP_ZC)) + disch * 0.5
    p, _ = fillet_polyline([d0, Vector(BL.COLD[0])], 1.0, 0.08)
    m.tube(p, BL.COLD_RO, 40, 0)
    return m.finish(None)


def loop_supports(mats):
    """Steel columns under the SG and the pump (loop 1 frame)."""
    floor = BASE_TOP
    m = Mesh("loop_supports", [mats["steel_clad"], mats["internals"]])
    z_sg = BL.SG_Z_TS0 - 1.22
    for k in range(3):
        a = math.radians(90 + 120 * k)
        p = (SG_C.x + 1.25 * math.cos(a), SG_C.y + 1.25 * math.sin(a))
        m.cyl((p[0], p[1], floor + 0.4), 0.32, z_sg - floor - 0.4, 20, 0)
        m.box((p[0], p[1], floor + 0.2), (1.1, 1.1, 0.4), 1)
        m.box((p[0], p[1], z_sg + 0.05), (0.9, 0.9, 0.12), 1)
    pump = BL.PUMP_C
    d_sg = math.atan2(SG_C.y - pump.y, SG_C.x - pump.x)
    d_cold = math.atan2(BL.COLD[0][1] - pump.y, BL.COLD[0][0] - pump.x)
    free = [a for a in (math.radians(30 + 60 * i) for i in range(6))
            if all(abs((a - b + math.pi) % (2 * math.pi) - math.pi) > math.radians(40) for b in (d_sg, d_cold))]
    for a in free[:3]:
        p = (pump.x + 1.15 * math.cos(a), pump.y + 1.15 * math.sin(a))
        m.cyl((p[0], p[1], floor + 0.4), 0.3, -0.4 - floor, 20, 0)
        m.box((p[0], p[1], floor + 0.2), (1.0, 1.0, 0.4), 1)
    return m.finish(None, bevel=0.01)


def build_other_loops(mats, om):
    templ = {"sg": simple_sg(mats), "pump": simple_pump(mats), "pipes": simple_pipes(mats)}
    sup = loop_supports(mats)
    for k, az in enumerate(LOOP_AZ, start=1):
        if k > 1:
            for nm, ob in templ.items():
                link_dup(ob, az, f"{nm}_loop{k}", "interior")
        link_dup(sup, az, f"supports_loop{k}", "interior")
    for ob in list(templ.values()) + [sup]:
        bpy.data.objects.remove(ob)


def pressurizer_pos():
    az = Q("pzr.azimuth", 222.0, "pressurizer azimuth (beyond the loop 4 pump, off the south view of loop 1)")
    r = Q("pzr.radius", 15.0, "pressurizer axis distance from the vessel axis")
    return Vector((r * math.cos(math.radians(az)), r * math.sin(math.radians(az)), 0))


def build_pressurizer(mats, om):
    """Pressurizer (about 16 m, estimated) with skirt, heads, nozzles on top and the surge line to the loop 4 hot leg."""
    c = pressurizer_pos()
    h_cyl = Q("pzr.cylinder_height", 13.2, "pressurizer straight shell height")
    r = Q("pzr.outer_radius", 1.25, "pressurizer outer radius")
    z0 = Q("pzr.bottom_z", 2.3, "bottom of the lower head (skirt top)")
    rh = r * 1.0
    m = Mesh("pressurizer", [mats["steel_dark"], mats["steel_clad"], mats["internals"]])
    prof = arc_pts(z0 + rh, rh, -90, 0, 20) + [(r, z0 + rh + h_cyl)] + arc_pts(z0 + rh + h_cyl, rh, 0, 90, 20)[1:]
    m.revolve(prof + [], 64, c, 0)
    top = z0 + 2 * rh + h_cyl
    m.cyl(c - Vector((0, 0, 0)) + Vector((0, 0, z0 - 2.3 + 0.0)), r + 0.1, 2.3 + 0.35, 64, 1)             # skirt
    m.cyl(c + Vector((0, 0, top - 0.45)), 0.5, 0.9, 32, 1)                                                  # spray/manway boss
    for k, (dx, dy) in enumerate(((0.55, 0.0), (-0.3, 0.5), (-0.3, -0.5))):                                  # safety and relief valve nozzles
        p = c + Vector((dx, dy, top - 0.2))
        m.cyl(p, 0.16, 1.1, 16, 1)
        m.cyl(p + Vector((0, 0, 1.1)), 0.24, 0.45, 16, 2)
    for zz in (z0 + 2.2, z0 + 6.5, z0 + 10.8):                                                              # girth welds
        m.cyl(c + Vector((0, 0, zz)), r + 0.03, 0.12, 64, 0)
    # heater penetration cluster under the bottom head: instrument stubs
    for k in range(6):
        a = math.pi * k / 3
        m.cyl(c + Vector((0.45 * math.cos(a), 0.45 * math.sin(a), z0 - 0.35)), 0.1, 0.5, 12, 2)
    ob = m.finish("interior", bevel=0.01)
    # surge line: from the loop 4 hot leg (top, mid run) up and over to the bottom of the pressurizer
    az4 = 270.0
    hl = Vector(BL.HOT[0]).lerp(Vector(BL.HOT[1]), 0.62)
    tee = rotated(hl, az4) + Vector((0, 0, BL.HOT_RO))
    p1 = Vector((tee.x, tee.y, Q("pzr.surge_line_height", 8.6, "height of the surge line horizontal run, above the loop 4 pump")))
    p2 = Vector((c.x, c.y, p1.z + 0.2))
    p3 = Vector((c.x, c.y, z0 - 0.9))
    pts, _ = fillet_polyline([tee - Vector((0, 0, 0.3)), p1, Vector((c.x, tee.y, p1.z)), Vector((c.x, c.y, p1.z)), p3], 0.9, 0.08)
    sl = Mesh("surge_line", [mats["steel_dark"]])
    sl.tube(pts, Q("pzr.surge_line_outer_radius", 0.22, "surge line outer radius"), 20)
    sl.finish("interior")
    return ob


def build_deck_and_walls(mats, om):
    """Operating deck (annular slab, open toward the south cameras) and low compartment walls (secondary shield)."""
    t = Q("deck.thickness", 0.8, "operating deck slab thickness")
    r_in = Q("deck.inner_radius", 4.8, "reactor cavity opening radius")
    ring = L3.revolve("deck", [(r_in, DECK_Z - t), (CONT_RI, DECK_Z - t), (CONT_RI, DECK_Z), (r_in, DECK_Z)], 192)
    w = wedge()
    cuts = [w]
    holes = []
    for az in LOOP_AZ:
        p = rotated(Vector((SG_C.x, SG_C.y, 0)), az)
        holes.append((p.x, p.y, 3.0))
    fw = Q("deck.feedwater_hole_radius", 0.8, "hole for the loop 1 feedwater riser")
    holes.append((fw_riser_xy()[0], fw_riser_xy()[1], fw))
    hole_objs = []
    for i, (x, y, rr) in enumerate(holes):
        hole_objs.append(L3.revolve(f"hole{i}", [(0, DECK_Z - 2), (rr, DECK_Z - 2), (rr, DECK_Z + 2), (0, DECK_Z + 2)], 48, origin=Vector((x, y, 0))))
    L3.apply_bool(ring, [w] + hole_objs, "DIFFERENCE")
    for o in hole_objs:
        bpy.data.objects.remove(o)
    w2 = wedge()
    L3.finish_mesh(ring, [om["concrete"], mats["cut"], om["concrete"]], [w2], None, bevel=0.0)
    bpy.data.objects.remove(w2.obj)
    bpy.data.objects.remove(w.obj)
    put(ring, MOD, "interior")
    mw = Mesh("compartment_walls", [om["concrete"]])
    for az in Q("walls.azimuths", [30.0, 120.0, 210.0], "secondary shield walls between the loops"):
        u, tt = L3.radial(az), L3.tangential(az)
        poly = [(u * r + tt * s * 0.6) for r, s in ((4.2, -1), (CONT_RI - 0.05, -1), (CONT_RI - 0.05, 1), (4.2, 1))]
        mw.poly_prism([(p.x, p.y) for p in poly], BASE_TOP + 0.01, Q("walls.top_z", 2.6, "top of the low compartment walls"))
    mw.finish("interior", bevel=0.05)


def fw_riser_xy():
    """Vertical rise of the loop 1 feedwater line: on the NRM axis of the SG, at y = feedwater_exit y."""
    y = PL("site.connections.feedwater_exit")[1]
    s_ = NRM * (y / NRM.y)
    return (SG_C.x + s_.x, SG_C.y + s_.y)


# ---------------------------------------------------------------------------
# Loop 1 steam generator, secondary side (cut like the SG shell: the half m >= 0 is kept)
# ---------------------------------------------------------------------------
def sgW(n, m, z):
    """World point from SG lane coordinates: n across the divider plate, m along it (m >= 0 is kept), z."""
    return Vector((SG_C.x + NRM.x * n + ELL.x * m, SG_C.y + NRM.y * n + ELL.y * m, z))


def sg_dims():
    pitch = BL.Q("sg.tube_pitch", 1.4 * TUBE_OD, "")
    row_dm = pitch * 0.866
    m_mean = BL.Q("sg.first_row_offset", 0.024, "") + 1.5 * row_dm
    n_rows = int(BL.Q("sg.shown_rows", 4, ""))
    d = dict(pitch=pitch, row_dm=row_dm, m_mean=m_mean, n_rows=n_rows, m_trench=m_mean + (n_rows - 1) * row_dm + 0.03,
             z_c=BL.SG_Z_BUNDLE - BL.SG_UBEND_MAX, a_max=BL.SG_UBEND_MAX)
    d["r_up_in"] = BL.SG_R_UP - BL.Q("sg.upper_shell_wall", 0.10, "")
    d["r_low_in"] = BL.SG_R_LOW - BL.Q("sg.lower_shell_wall", 0.095, "")
    d["z_cyl"] = BL.SG_Z_TOP - BL.SG_R_UP
    d["r_w_in"] = PL("sg_secondary.wrapper_inner_radius")
    d["t_w"] = PL("sg_secondary.wrapper_thickness")
    d["z_w0"] = BL.SG_Z_TS1 + PL("sg_secondary.wrapper_bottom_above_tubesheet")
    d["z_deck"] = PL("sg_secondary.separator_deck_z")
    d["z_fw"] = PL("sg_secondary.feedring_z")
    d["r_ring"] = PL("sg_secondary.feedring_radius")
    d["id_ring"] = PL("sg_secondary.feedring_pipe_id")
    d["z_level"] = PL("sg_secondary.normal_water_level_z")
    d["dz0"], d["dz1"] = PL("sg_secondary.dryer_z0"), PL("sg_secondary.dryer_z1")
    d["r_noz"] = PL("sg_secondary.steam_outlet_nozzle_id") / 2
    d["z_noz_top"] = BL.SG_Z_TOP + BL.Q("sg.steam_nozzle_height", 0.55, "")
    d["sep_d"] = PL("sg_secondary.primary_separator_diameter")
    d["sep_h"] = PL("sg_secondary.primary_separator_height")
    d["sep_n"] = int(PL("sg_secondary.primary_separator_count"))
    d["fw_id"] = PL("sg_secondary.feedwater_nozzle_id")
    return d


def sg_cutter(z0=1.5, z1=40.0):
    return L3.halfspace_cut("sgsec_cut", SG_C, -ELL, z0, z1)


def cut_half(ob, mats_list, inner_test=None, bevel=0.0, part="interior", sharp=35, use_self=False):
    c = sg_cutter()
    L3.apply_bool(ob, [c], "DIFFERENCE", use_self=use_self)
    L3.finish_mesh(ob, mats_list, [c], inner_test, bevel=bevel, sharp_deg=sharp)
    bpy.data.objects.remove(c.obj)
    if part:
        put(ob, MOD, part)
    return ob


def hollow_tube(m, pts, r_out, r_in, sides=32, mats=(0, 1, 2)):
    """Closed hollow tube (outer wall, inner wall, annular end faces) swept along pts."""
    bm = m.bm
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tang = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = Z_AXIS if abs(tang[0].z) < 0.9 else Vector((1, 0, 0))
    nrm = tang[0].cross(ref).normalized()
    outer, inner = [], []
    for i in range(n):
        t = tang[i]
        nrm = (nrm - t * nrm.dot(t)).normalized()
        b = t.cross(nrm)
        outer.append([bm.verts.new(pts[i] + (nrm * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r_out) for k in range(sides)])
        inner.append([bm.verts.new(pts[i] + (nrm * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r_in) for k in range(sides)])
    n0 = len(bm.faces)
    for i in range(n - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            bm.faces.new((outer[i][k], outer[i][k2], outer[i + 1][k2], outer[i + 1][k]))
            bm.faces.new((inner[i][k2], inner[i][k], inner[i + 1][k], inner[i + 1][k2]))
    for i in (0, n - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            bm.faces.new((outer[i][k], outer[i][k2], inner[i][k2], inner[i][k]))
    m._tag(n0, mats[1])


def closed_tube(m, pts, r, sides=24):
    """Tube swept along pts, closed with flat end caps (a valid solid for the boolean operations)."""
    bm = m.bm
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tang = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = Z_AXIS if abs(tang[0].z) < 0.9 else Vector((1, 0, 0))
    nrm = tang[0].cross(ref).normalized()
    rings = []
    for i in range(n):
        t = tang[i]
        nrm = (nrm - t * nrm.dot(t)).normalized()
        b = t.cross(nrm)
        rings.append([bm.verts.new(pts[i] + (nrm * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r) for k in range(sides)])
    for i in range(n - 1):
        for k in range(sides):
            bm.faces.new((rings[i][k], rings[i][(k + 1) % sides], rings[i + 1][(k + 1) % sides], rings[i + 1][k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def swirl_barrel_mesh(m, c, d, mat_out, mat_vane):
    """One swirl vane separator centered on the vertical axis through c (world xy), starting at z = deck."""
    r_o = d["sep_d"] / 2
    wall = BL.Q("sg.separator_wall", 0.012, "separator barrel wall thickness (drawn)")
    z0, h = d["z_deck"], d["sep_h"]
    prof = [(r_o - wall, z0 - 0.05), (r_o, z0 - 0.05), (r_o, z0 + h), (r_o + 0.035, z0 + h), (r_o + 0.035, z0 + h + 0.05), (r_o - wall, z0 + h + 0.05)]
    m.revolve(prof, 40, (c.x, c.y, 0), mat_out)
    hub_h = 0.5
    m.revolve([(0, z0), (0.07, z0), (0.07, z0 + hub_h), (0.03, z0 + hub_h + 0.1), (0, z0 + hub_h + 0.12)], 20, (c.x, c.y, 0), mat_vane)
    nb, nz = 7, 9
    r_h, r_i = 0.065, r_o - wall - 0.004
    for b in range(nb):
        a0 = 2 * math.pi * b / nb
        slices = []
        for i in range(nz + 1):
            f = i / nz
            ang = a0 + 1.05 * f
            z = z0 + 0.04 + 0.42 * f
            dt = 0.006 / r_i
            quad = []
            for rr, da in ((r_h, -dt), (r_i, -dt), (r_i, dt), (r_h, dt)):
                quad.append(m.bm.verts.new((c.x + rr * math.cos(ang + da), c.y + rr * math.sin(ang + da), z)))
            slices.append(quad)
        n0 = len(m.bm.faces)
        for i in range(nz):
            for k in range(4):
                k2 = (k + 1) % 4
                m.bm.faces.new((slices[i][k], slices[i][k2], slices[i + 1][k2], slices[i + 1][k]))
        m.bm.faces.new(slices[0])
        m.bm.faces.new(list(reversed(slices[-1])))
        m._tag(n0, mat_vane)


def separator_layout(d):
    """(n, m) of the primary separators: 4 + 12 on two rings, laid out so that some are centered on the cut plane (half barrels)."""
    out = []
    n_ring1 = 4
    n_ring2 = d["sep_n"] - n_ring1
    r1, r2 = Q("sg.separator_ring1_radius", 0.55, "radius of the inner ring of separators"), Q("sg.separator_ring2_radius", 1.12, "radius of the outer ring")
    for k in range(n_ring1):
        th = math.pi / 2 * k
        out.append((r1 * math.sin(th), r1 * math.cos(th)))
    for k in range(n_ring2):
        th = 2 * math.pi * k / n_ring2
        out.append((r2 * math.sin(th), r2 * math.cos(th)))
    # +0.3 mm: axes exactly in the cutting plane make the exact boolean fail
    return [(round(n, 6), round(mm, 6) + 3e-4) for n, mm in out if mm > -d["sep_d"] * 0.49]


def dryer_wave(z, d, amp):
    """Triangle wave of the chevron plates (period 0.22 m), zero at the bottom of the pack."""
    t = (z - d["dz0"]) / Q("sg.chevron_period", 0.22, "chevron plate period along the flow")
    return amp * (4.0 * abs((t - 0.25) % 1.0 - 0.5) - 1.0)


def build_sg_secondary(mats, om):
    d = sg_dims()
    t0 = time.time()
    steel_out, steel_in, internals, cut, dark = mats["steel_dark"], mats["steel_clad"], mats["internals"], mats["cut"], om["bundle_black"]
    z_c, a_max, ts1 = d["z_c"], d["a_max"], BL.SG_Z_TS1
    r_wi, t_w = d["r_w_in"], d["t_w"]

    # wrapper shell (from just above the tubesheet to the separator deck) and the dark riser chamber above the tube bundle
    wr = L3.revolve("sg_wrapper", [(r_wi + t_w, d["z_w0"]), (r_wi + t_w, d["z_deck"]), (r_wi, d["z_deck"]), (r_wi, d["z_w0"])], 160, origin=SG_C)
    cut_half(wr, [steel_out, cut, steel_in], bevel=0.003)
    z_a = z_c + a_max - 0.05
    riser = L3.revolve("sg_riser_chamber", [(0, z_a), (r_wi - 0.002, z_a), (r_wi - 0.002, d["z_deck"] - 0.01), (0, d["z_deck"] - 0.01)], 160, origin=SG_C)
    tr = L3.halfspace_cut("riser_trench", SG_C + ELL * d["m_trench"], -ELL, 5.0, 40.0)
    L3.apply_bool(riser, [tr], "DIFFERENCE")
    bpy.data.objects.remove(tr.obj)
    L3.finish_mesh(riser, [dark], [], None, bevel=0.0)
    put(riser, MOD, "interior")

    # tube support plates: seen as thin bright bands at the edge of the tube pocket
    mp = Mesh("sg_tube_support_plates", [internals, cut])
    n_tsp = int(PL("sg_secondary.tube_support_plate_count"))
    t_tsp = PL("sg_secondary.tube_support_plate_thickness")
    m_s = d["m_trench"] - 0.002
    n_e = math.sqrt(max(r_wi ** 2 - m_s ** 2, 1e-6))
    poly = [(-n_e, m_s), (n_e, m_s)] + [(r_wi * math.cos(math.radians(a)), r_wi * math.sin(math.radians(a)))
                                           for a in [math.degrees(math.atan2(m_s, n_e)) + k * (180 - 2 * math.degrees(math.atan2(m_s, n_e))) / 40 for k in range(1, 40)]][::-1] if False else None
    arc_a0 = math.atan2(m_s, n_e)
    poly = [(n_e, m_s)] + [(r_wi * math.cos(arc_a0 + (math.pi - 2 * arc_a0) * k / 40), r_wi * math.sin(arc_a0 + (math.pi - 2 * arc_a0) * k / 40)) for k in range(1, 40)] + [(-n_e, m_s)]
    for k in range(n_tsp):
        z = ts1 + (z_c - ts1) * (k + 0.5) / n_tsp
        pw = [sgW(nn, mm, 0) for nn, mm in poly]
        mp.poly_prism([(p.x, p.y) for p in pw], z - t_tsp / 2, z + t_tsp / 2)
    mp.finish("interior", bevel=0.002)

    # separator deck with one hole under each barrel, then the barrels with their swirl vanes
    deck = L3.revolve("sg_sep_deck", [(0, d["z_deck"] - 0.14), (d["r_up_in"] + 0.02, d["z_deck"] - 0.14), (d["r_up_in"] + 0.02, d["z_deck"]), (0, d["z_deck"])], 160, origin=SG_C)
    lay = separator_layout(d)
    cut_half(deck, [internals, cut, internals], bevel=0.004)

    bar = Mesh("sg_separators", [internals, internals, dark])
    for n, mm in lay:
        swirl_barrel_mesh(bar, sgW(n, mm, 0), d, 0, 1)
        c = sgW(n, mm, 0)  # dark opening: the riser chamber seen through the deck
        bar.revolve([(0, d["z_deck"] + 0.002), (d["sep_d"] / 2 - 0.015, d["z_deck"] + 0.002), (d["sep_d"] / 2 - 0.015, d["z_deck"] + 0.004), (0, d["z_deck"] + 0.004)], 40, (c.x, c.y, 0), 2)
    bob = bar.finish(None, smooth=True)
    cut_half(bob, [internals, cut, internals], bevel=0.0, use_self=True)

    # chevron dryer pack: vertical zigzag plates extruded from the cut plane, no boolean
    amp = Q("sg.chevron_amplitude", 0.028, "chevron plate amplitude")
    pitch_p = Q("sg.chevron_pitch", 0.085, "distance between chevron plates")
    n_c = Q("sg.dryer_passage_n", 0.5, "n of the chevron passage the molecule follows")
    zs = [d["dz0"] + i * (d["dz1"] - d["dz0"]) / 72 for i in range(73)]
    dm = Mesh("sg_dryer", [internals, cut])
    k_lo, k_hi = int(math.floor((-d["r_up_in"] - n_c) / pitch_p)), int(math.ceil((d["r_up_in"] - n_c) / pitch_p))
    tp = 0.005
    for k in range(k_lo, k_hi + 1):
        n_k = n_c + (k + 0.5) * pitch_p
        if abs(n_k) > d["r_up_in"] - 0.12:
            continue
        L = math.sqrt(d["r_up_in"] ** 2 - n_k ** 2) - 0.06
        zz = [z for z in zs]
        left = [(n_k + dryer_wave(z, d, amp) - tp / 2, z) for z in zz]
        right = [(n_k + dryer_wave(z, d, amp) + tp / 2, z) for z in zz][::-1]
        outline = left + right
        n0 = len(dm.bm.faces)
        front = [dm.bm.verts.new(sgW(nn, 0.0, z)) for nn, z in outline]
        back = [dm.bm.verts.new(sgW(nn, L, z)) for nn, z in outline]
        f0 = dm.bm.faces.new(list(reversed(front)))
        dm.bm.faces.new(back)
        for i in range(len(outline)):
            j = (i + 1) % len(outline)
            dm.bm.faces.new((front[i], front[j], back[j], back[i]))
        dm._tag(n0, 0)
        f0.material_index = 1
    # perimeter ring (drain skirt) at the bottom and the top of the pack
    for zr in (d["dz0"] - 0.02, d["dz1"] - 0.02):
        dm.revolve([(d["r_up_in"] - 0.09, zr), (d["r_up_in"] - 0.02, zr), (d["r_up_in"] - 0.02, zr + 0.05), (d["r_up_in"] - 0.09, zr + 0.05)], 128, (SG_C.x, SG_C.y, 0), 0)
    dry = dm.finish(None, smooth=False)
    cut_half(dry, [internals, cut], bevel=0.0)

    # steam outlet: flow restrictor plate with 7 venturis (1 + 6) at the nozzle inlet
    z_in = d["z_cyl"] + math.sqrt(d["r_up_in"] ** 2 - d["r_noz"] ** 2)
    zr0 = z_in + 0.02
    plate = L3.revolve("sg_restrictor", [(0, zr0), (d["r_noz"] + 0.02, zr0), (d["r_noz"] + 0.02, zr0 + 0.26), (0, zr0 + 0.26)], 96, origin=SG_C)
    vm = Mesh("venturi_cutters", [internals])
    r_th = math.sqrt(PL("sg_secondary.flow_restrictor_throat_area") / 7 / math.pi)
    r_in_v = r_th * 1.25
    vprof = [(0, zr0 - 0.05), (r_in_v, zr0 - 0.05), (r_in_v, zr0), (r_th, zr0 + 0.09), (r_th, zr0 + 0.12), (r_in_v + 0.005, zr0 + 0.26), (r_in_v + 0.005, zr0 + 0.31), (0, zr0 + 0.31)]
    for k in range(7):
        if k == 0:
            xy = (0.0, 0.0)
        else:
            a = math.pi / 3 * (k - 1)
            xy = (0.215 * math.cos(a), 0.215 * math.sin(a))
        c = sgW(xy[0], xy[1], 0)
        vm.revolve(vprof, 40, (c.x, c.y, 0), 0)
    vob = vm.finish(None, smooth=False)
    L3.apply_bool(plate, [vob], "DIFFERENCE", use_self=True)
    bpy.data.objects.remove(vob)
    cut_half(plate, [internals, cut, internals], bevel=0.003)

    # feedring (hollow, with the nozzle tee: outer solids united, bores subtracted), cut with the half
    r_r, id_r = d["r_ring"], d["id_ring"]
    ro_r, ri_r = id_r / 2 + 0.03, id_r / 2
    ring_pts = [sgW(r_r * math.cos(a), r_r * math.sin(a), d["z_fw"]) for a in [math.radians(-12) + k * math.radians(204) / 60 for k in range(61)]]
    ro_n, ri_n = d["fw_id"] / 2 + 0.035, d["fw_id"] / 2
    nz_o = [sgW(3.05, 0, d["z_fw"]), sgW(r_r, 0, d["z_fw"])]
    nz_i = [sgW(3.2, 0, d["z_fw"]), sgW(r_r, 0, d["z_fw"])]
    o_m, i_m = Mesh("fr_o", [internals]), Mesh("fr_i", [internals])
    for mm_, pr, pn, rr, rn in ((o_m, ring_pts, nz_o, ro_r, ro_n), (i_m, ring_pts, nz_i, ri_r, ri_n)):
        closed_tube(mm_, pr, rr, 24)
        closed_tube(mm_, pn, rn, 28)
    fo, fi = o_m.finish(None, smooth=False), i_m.finish(None, smooth=False)
    L3.apply_bool(fo, [fi], "DIFFERENCE", use_self=True)
    bpy.data.objects.remove(fi)
    fo.name = "sg_feedring"
    cut_half(fo, [internals, cut, internals], bevel=0.0)

    jm = Mesh("sg_jtubes", [internals])
    n_j = int(Q("sg.jtube_count", 20, "J-tubes on the kept half of the feedring"))
    j_ang = [math.radians(8.0)] + [math.radians(14.0 + 160.0 * (k + 0.5) / n_j) for k in range(n_j - 1)]
    for a in j_ang:
        u = lambda r_, z_: sgW(r_ * math.cos(a), r_ * math.sin(a), z_)  # noqa: E731
        zt = d["z_fw"] + ro_r - 0.02
        pts = [u(r_r, zt), u(r_r, zt + 0.42)]
        for k in range(1, 12):
            th = math.pi * k / 12
            pts.append(u(r_r - 0.1 + 0.1 * math.cos(th), zt + 0.42 + 0.1 * math.sin(th)))
        pts += [u(r_r - 0.2, zt + 0.42), u(r_r - 0.2, zt + 0.12)]
        jm.tube(pts, 0.042, 12, 0)
    jm.finish("interior")

    # subtle water level surface
    sm = Mesh("sg_water_level", [om["water"]])
    n_e = d["r_up_in"] - 0.01
    poly = [(n_e * math.cos(math.pi * k / 60), n_e * math.sin(math.pi * k / 60)) for k in range(61)]
    pw = [sgW(nn, mm, d["z_level"]) for nn, mm in poly]
    f = sm.bm.faces.new([sm.bm.verts.new(p) for p in pw])
    sm.finish("interior", smooth=False)

    print(f"[nuclear] sg secondary pieces: {time.time() - t0:.1f} s")
    return sg_paths(d)


def sg_paths(d):
    """Centerlines of the M2 segments inside the loop 1 SG (world points)."""
    H = HANDOFF
    z_h = H.z
    pitch, m_mean = d["pitch"], d["m_mean"]
    r_b = Q("sg.hero_bubble_radius", 0.0035, "radius of the hero bubble at m2_start")
    m_front = m_mean - TUBE_R - r_b
    n_t = (H - SG_C).dot(NRM)
    m2_start = sgW(n_t, m_front, z_h)
    n_g = n_t + pitch / 2
    z_c = d["z_c"]
    # 1. sg_bundle: front of the tube, slip into the gap between two tubes of the front row, up to the end of the straight legs, out in front, up to the bundle top
    bundle = [m2_start, sgW(n_t + 0.004, m_front + 0.002, z_h + 0.05), sgW(n_g, m_mean, z_h + 0.14), sgW(n_g, m_mean, z_c - 0.25),
              sgW(n_g, m_mean - TUBE_R - 0.004, z_c - 0.05), sgW(n_g, m_front, z_c + 0.15), sgW(n_g, 0.03, BL.SG_Z_BUNDLE + 0.1)]
    # 2. riser chamber up to the deck, helix inside the separator centered on the cut plane
    n_s = Q("sg.separator_ring1_radius", 0.55, "")
    z0, h = d["z_deck"], d["sep_h"]
    sep = [bundle[-1], sgW(lerp(n_g, n_s, 0.5), 0.02, lerp(BL.SG_Z_BUNDLE, z0, 0.5)), sgW(n_s, 0.0, z0 - 0.1), sgW(n_s, 0.0, z0 + 0.05)]
    r_o = d["sep_d"] / 2
    n_turns = Q("sg.swirl_turns", 4.0, "swirl turns of the primary separator path")
    steps = 120
    for i in range(1, steps + 1):
        f = i / steps
        z = z0 + 0.05 + (h - 0.05) * f
        rad = 0.02 + (r_o - 0.05) * smooth(f, 0.0, 0.25)
        ang = 2 * math.pi * n_turns * f - math.pi / 2
        if f > 0.9:  # leaves straight up the axis
            rad *= (1 - f) / 0.1
        sep.append(sgW(n_s + rad * math.cos(ang), rad * math.sin(ang), z))
    sep.append(sgW(n_s, 0.0, z0 + h + 0.12))
    # 3. dryers: from the separator outlet to the passage, zigzag through the pack
    dz0, dz1 = d["dz0"], d["dz1"]
    amp = Q("sg.chevron_amplitude", 0.028, "")
    n_c = Q("sg.dryer_passage_n", 0.5, "")
    m_p = 0.014
    dry = [sep[-1], sgW(lerp(n_s, n_c, 0.7), 0.01, dz0 - 0.55), sgW(n_c, m_p, dz0 - 0.05)]
    for i in range(0, 73):
        z = dz0 + (dz1 - dz0) * i / 72
        dry.append(sgW(n_c + dryer_wave(z, d, amp * 0.8) + 0.0, m_p, z))
    # 4. steam dome, flow restrictor (center venturi) and nozzle
    z_in = d["z_cyl"] + math.sqrt(d["r_up_in"] ** 2 - d["r_noz"] ** 2)
    nz_top = sgW(0, 0, d["z_noz_top"])
    out = [dry[-1], sgW(lerp(dry[-1].dot(NRM) - SG_C.dot(NRM), 0, 0.5), 0.01, dz1 + 0.9), sgW(0, 0.0, z_in - 0.45), sgW(0, 0.0, z_in), nz_top]
    return {"paths": {"sg_bundle": bundle, "sg_separators": sep, "sg_dryers": dry, "sg_steam_outlet": out},
            "points": {"m2_start": m2_start}}


def smooth(x, a, b):
    return L3.smoothstep(a, b, x)


# ---------------------------------------------------------------------------
# Fuel insert: assembly corner, one rod cut open, pellet temperature material
# ---------------------------------------------------------------------------
def fuel_profile_defaults():
    """Average rod temperatures (degC) from out/fuel1d.json: pellet center, pellet surface, cladding outer."""
    try:
        with open(os.path.join(C.ROOT, "out", "fuel1d.json")) as fh:
            h = json.load(fh)["headline"]
        return h["pellet_centerline_avg_c"], h["pellet_surface_avg_c"], h["clad_outer_avg_c"]
    except (OSError, KeyError, ValueError):
        return 1253.0, 538.0, 339.0


def pellet_material():
    """Cut face of a pellet: parabolic radial temperature T(r) = T_s + (T_c - T_s) (1 - (r/R)^2), shown as emission.

    The video sets the Value nodes named T_center_c, T_surface_c, T_clad_c (degC) from out/fuel1d.json; T_ref_max_c is the
    temperature drawn orange-white. Colors: heat cascade gold (285 degC) -> orange (330 degC) -> orange-white.
    Texture coordinates are the OBJECT ones: the object origin sits on the rod axis, z along the rod.
    """
    t_c, t_s, t_clad = fuel_profile_defaults()
    m = bpy.data.materials.new("nuc_pellet")
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links
    for n in list(N):
        N.remove(n)
    out = N.new("ShaderNodeOutputMaterial")

    def val(name, v):
        n = N.new("ShaderNodeValue")
        n.label = name
        n.name = name
        n.outputs[0].default_value = v
        return n
    vc, vs, vcl, vmax = val("T_center_c", t_c), val("T_surface_c", t_s), val("T_clad_c", t_clad), val("T_ref_max_c", 1500.0)
    vr = val("pellet_radius_m", PL("fuel.pellet_radius"))
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    Lk.new(tc.outputs["Object"], sep.inputs[0])
    comb = N.new("ShaderNodeCombineXYZ")
    Lk.new(sep.outputs["X"], comb.inputs["X"])
    Lk.new(sep.outputs["Y"], comb.inputs["Y"])
    ln_ = N.new("ShaderNodeVectorMath"); ln_.operation = "LENGTH"
    Lk.new(comb.outputs[0], ln_.inputs[0])

    def math(op, a=None, b=None, clamp=False):
        n = N.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                Lk.new(x.outputs["Value"] if x.bl_idname == "ShaderNodeVectorMath" else x.outputs[0], n.inputs[i])
        return n
    rn = math("DIVIDE", ln_, vr)                       # r / R
    rn2 = math("MULTIPLY", rn, rn, clamp=True)
    dT = math("SUBTRACT", vc, vs)
    T = math("ADD", vs, math("MULTIPLY", dT, math("SUBTRACT", 1.0, rn2)))
    u = math("DIVIDE", math("SUBTRACT", T, vcl), math("SUBTRACT", vmax, vcl), clamp=True)
    ramp = N.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    gold, orange = temp_color_lin(285.0), temp_color_lin(330.0)
    stops = [(0.0, gold), (0.22, orange), (0.60, (1.0, 0.55, 0.20)), (1.0, (1.0, 0.80, 0.52))]
    cr.elements[0].position, cr.elements[0].color = 0.0, (*stops[0][1], 1)
    cr.elements[1].position, cr.elements[1].color = 1.0, (*stops[-1][1], 1)
    for pos, col in stops[1:-1]:
        e = cr.elements.new(pos)
        e.color = (*col, 1)
    Lk.new(u.outputs[0], ramp.inputs["Fac"])
    em = N.new("ShaderNodeEmission")
    Lk.new(ramp.outputs["Color"], em.inputs["Color"])
    strength = math("ADD", 0.7, math("MULTIPLY", math("MULTIPLY", u, u), 2.4))
    Lk.new(strength.outputs[0], em.inputs["Strength"])
    bs = N.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = 0.6
    Lk.new(ramp.outputs["Color"], bs.inputs["Base Color"])
    mix = N.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.8
    Lk.new(bs.outputs[0], mix.inputs[1])
    Lk.new(em.outputs[0], mix.inputs[2])
    Lk.new(mix.outputs[0], out.inputs["Surface"])
    return m


def bubble_material():
    """Thin bright rim, transparent inside (palette rule: never a filled sphere)."""
    m = bpy.data.materials.new("nuc_bubble")
    m.use_nodes = True
    N, Lk = m.node_tree.nodes, m.node_tree.links
    for n in list(N):
        N.remove(n)
    out = N.new("ShaderNodeOutputMaterial")
    lw = N.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    rim = N.new("ShaderNodeMath"); rim.operation = "POWER"; rim.inputs[1].default_value = 6.0
    Lk.new(lw.outputs["Facing"], rim.inputs[0])              # Facing: 0 at the center, 1 at the silhouette
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*hex_lin(C.P("plant")["bubble_rim"]), 1)
    em.inputs["Strength"].default_value = 3.0
    tr = N.new("ShaderNodeBsdfTransparent")
    gl = N.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.04
    mix_a = N.new("ShaderNodeMixShader")
    Lk.new(rim.outputs[0], mix_a.inputs[0])
    Lk.new(tr.outputs[0], mix_a.inputs[1])
    Lk.new(em.outputs[0], mix_a.inputs[2])
    Lk.new(mix_a.outputs[0], out.inputs["Surface"])
    return m


def half_revolve(m, prof, seg, mat, cut_mat, a0=-90.0, a1=90.0):
    """Half solid of revolution about the local z axis (angles a0..a1 from local +x): rings, plus the two flat meridian faces."""
    bm = m.bm
    rings = []
    for r, z in prof:
        row = []
        for k in range(seg + 1):
            a = math.radians(a0 + (a1 - a0) * k / seg)
            row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(row)
    n0 = len(bm.faces)
    for i in range(len(prof)):
        j = (i + 1) % len(prof)
        if prof[i][0] < 1e-9 and prof[j][0] < 1e-9:
            continue
        for k in range(seg):
            vs = [rings[i][k], rings[i][k + 1], rings[j][k + 1], rings[j][k]]
            uniq = []
            for v in vs:
                if v not in uniq:
                    uniq.append(v)
            if len(uniq) >= 3:
                bm.faces.new(uniq)
    m._tag(n0, mat)
    n1 = len(bm.faces)
    bm.faces.new([row[0] for row in rings])
    bm.faces.new([row[-1] for row in reversed(rings)])
    m._tag(n1, cut_mat)


def pellet_profile(R, h, ch, r_dish, d_dish, n_arc=8):
    """(r, z) outline of one pellet with chamfers and dished ends, z from 0 to h (closed along the axis)."""
    prof = []
    rc = (r_dish ** 2 + d_dish ** 2) / (2 * d_dish)           # dish sphere radius
    for k in range(n_arc + 1):                                  # bottom dish, from the axis out
        r = r_dish * k / n_arc
        prof.append((r, d_dish - (rc - math.sqrt(max(rc ** 2 - r ** 2, 0.0)))))
    prof += [(R - ch, 0.0), (R, ch), (R, h - ch), (R - ch, h)]
    for k in range(n_arc, -1, -1):                              # top dish, from the rim to the axis
        r = r_dish * k / n_arc
        prof.append((r, h - d_dish + (rc - math.sqrt(max(rc ** 2 - r ** 2, 0.0)))))
    return prof


def build_fuel_insert(mats, om):
    P_ = PL("fuel.pin_pitch")
    r_clad_o, r_clad_i, r_pel = PL("fuel.clad_outer_radius"), PL("fuel.clad_inner_radius"), PL("fuel.pellet_radius")
    half = Q("fuel.insert_half_height", 0.6, "half length of the rods and of the subchannel path around fuel_insert")
    h_pel = Q("fuel.pellet_height", 0.0098, "pellet height (UO2 pellet, 9.8 mm)")
    ch = Q("fuel.pellet_chamfer", 0.0004, "pellet chamfer")
    r_dish, d_dish = Q("fuel.dish_radius", 0.0028, "pellet end dish radius"), Q("fuel.dish_depth", 0.00035, "pellet end dish depth")
    rho = Q("fuel.insert_rotation_deg", 55.0, "rotation about z so that the cut faces the south cameras (az -80)")
    O = FUEL_INSERT
    frame = bpy.data.objects.new("fuel_insert_frame", None)
    bpy.context.scene.collection.objects.link(frame)
    frame.location, frame.rotation_euler = O, (0, 0, math.radians(rho))
    put(frame, MOD, "detail")
    zirc = principled("nuc_zirc", C.P("zircaloy"), 0.85, 0.38)
    grid_m = principled("nuc_grid", C.P("spacer_grid"), 0.9, 0.35)
    gt_m = principled("nuc_guide_tube", C.P("zircaloy"), 0.85, 0.34)
    pel_m = pellet_material()
    clad_gold = C.emission("nuc_clad_gold", "#F2B134", 1.6)
    ceramic = principled("nuc_ceramic", "#2C2A28", 0.0, 0.7)
    cut_c = (-0.5 * P_, -0.5 * P_)
    nrm = Vector((1, 1, 0)).normalized()

    def parent(ob):
        ob.parent = frame
        put(ob, MOD, "detail")
        return ob

    # lattice rods behind the cut plane (s = a + b >= 0 in pitch units), the cut rod itself on the plane
    gts = {(1.5, 1.5), (0.5, 3.5), (3.5, 0.5), (3.5, 3.5)}
    rods = Mesh("fuel_rods", [zirc, gt_m])
    for ia in range(-3, 8):
        for ib in range(-3, 8):
            a, b = ia - 0.5, ib - 0.5
            if a < -1.5 or b < -1.5 or a > 3.5 or b > 3.5 or a + b < -0.5:
                continue
            rod_r = r_clad_o if (a, b) not in gts else 0.00612
            mt = 1 if (a, b) in gts else 0
            rods.revolve([(0, -half), (rod_r * 0.7, -half), (rod_r, -half + 0.012), (rod_r, half - 0.012), (rod_r * 0.7, half), (0, half)],
                         24, (a * P_, b * P_, 0), mt)
    parent(rods.finish(None, bevel=0.0))

    # spacer grid: straps between the rods (kept only behind the cut plane), dimples, mixing vanes
    z_g, h_g, t_g = Q("fuel.grid_z_offset", 0.027, "spacer grid center above fuel_insert"), 0.040, 0.00045
    gm = Mesh("fuel_spacer_grid", [grid_m])
    segs = []
    for k in range(-2, 6):
        for l in range(-2, 5):
            for (dk, dl) in ((1, 0), (0, 1)):
                k2, l2 = k + dk, l + dl
                if k2 > 4 or l2 > 4:
                    continue
                if k + l < -1 or k2 + l2 < -1:
                    continue
                if min(k, k2, l, l2) < -1 or (k + l == -1 and k2 + l2 == -1):
                    continue
                segs.append(((k * P_, l * P_), (k2 * P_, l2 * P_)))
    for (x0, y0), (x1, y1) in segs:
        cxy = ((x0 + x1) / 2, (y0 + y1) / 2)
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
        gm.box((cxy[0], cxy[1], z_g), (P_ + t_g, t_g, h_g), 0, ang)
    for k in range(-1, 5):                         # mixing vanes: small tilted flaps at the strap crossings
        for l in range(-1, 5):
            if k + l < 0:
                continue
            gm.box((k * P_ + 0.0018, l * P_ + 0.0018, z_g + h_g / 2 + 0.0018), (0.0045, 0.0003, 0.004), 0, 45 + 8 * ((k + l) % 2))
    parent(gm.finish(None, bevel=0.0, smooth=False))

    # the cut rod: cladding (half tube), pellet stack (half pellets), in rod-local coordinates (x toward the removed side's opposite)
    ang_n = math.degrees(math.atan2(nrm.y, nrm.x))
    n_pel = int(2 * half / h_pel)
    cm = Mesh("fuel_cladding_cut", [zirc, clad_gold])
    half_revolve(cm, [(r_clad_i, -half), (r_clad_o, -half), (r_clad_o, half), (r_clad_i, half)], 48, 0, 1)
    clad = cm.finish(None, bevel=0.0)
    clad.location, clad.rotation_euler = (cut_c[0], cut_c[1], 0), (0, 0, math.radians(ang_n))
    parent(clad)
    pm = Mesh("fuel_pellets_cut", [ceramic, pel_m])
    prof0 = pellet_profile(r_pel, h_pel, ch, r_dish, d_dish)
    z0 = -n_pel * h_pel / 2
    one = Mesh("pellet_template", [ceramic, pel_m])
    for i in range(n_pel):
        prof = [(r, z0 + i * h_pel + z) for r, z in prof0]
        half_revolve(pm, prof, 32, 0, 1)
    pel = pm.finish(None, bevel=0.0, sharp=50)
    pel.location, pel.rotation_euler = (cut_c[0], cut_c[1], 0), (0, 0, math.radians(ang_n))
    parent(pel)
    one.bm.free()
    # end plugs of the cut rod beyond the pellet stack are out of frame: skip

    # neutron, nucleus pair (hidden by default) and the fission site
    smat_n = C.emission("nuc_neutron", "#5FB4FF", 6.0)
    smat_f = C.emission("nuc_nucleus", "#FF9A4A", 5.0)
    site_local = Vector((0.0006, 0.0014, 0.0))  # in cut-rod local coords: just behind the cut face
    c_world_local = Vector((cut_c[0], cut_c[1], 0)) + Matrix.Rotation(math.radians(ang_n), 3, "Z") @ site_local
    for nm, mat_, pos, rr in (("neutron", smat_n, c_world_local + Vector((-0.004, -0.004, 0.0)), 0.00045),
                              ("nucleus_a", smat_f, c_world_local + Vector((0.0, 0.0, 0.0006)), 0.0007),
                              ("nucleus_b", smat_f, c_world_local + Vector((0.0, 0.0, -0.0006)), 0.0007)):
        sm = Mesh(nm, [mat_])
        sm.revolve(L3.arc(0.0, rr, -90, 90, 12), 24, (0, 0, 0), 0)
        ob = sm.finish(None)
        ob.location = pos
        ob.hide_render = True
        ob.hide_viewport = True
        parent(ob)
    site = bpy.data.objects.new("fission_site", None)
    bpy.context.scene.collection.objects.link(site)
    site.empty_display_type, site.empty_display_size = "SPHERE", 0.0008
    site.location = c_world_local
    parent(site)
    # vertical line through the middle of the subchannel (the 0.45 mm strap crossing at the grid is ignored: the molecule is drawn larger)
    sub = {"core_subchannel": [O + Vector((0, 0, -half)), O.copy(), O + Vector((0, 0, half))]}
    return {"paths": sub, "points": {"fuel_insert": O.copy()}}


# ---------------------------------------------------------------------------
# handoff_1: smooth real-size tubes around the point (built by build_loop as u_tubes_hi) and nucleate boiling bubbles
# ---------------------------------------------------------------------------
def build_handoff(mats, om):
    d = sg_dims()
    hi = bpy.data.objects.get("u_tubes_hi")
    if hi is not None:
        put(hi, MOD, "detail")
        hi.data.materials.clear()
        hi.data.materials.append(principled("nuc_tube_hi", C.P("steel_clad"), 0.8, 0.42))
    pitch, row_dm, m_mean = d["pitch"], d["row_dm"], d["m_mean"]
    n_t = (HANDOFF - SG_C).dot(NRM)
    z_h = HANDOFF.z
    rnd = random.Random(Q("handoff.seed", 7, "seed of the bubble layout"))
    zone = Q("handoff.hi_res_radius", 0.085, "")
    tubes = []
    for j in range(d["n_rows"]):
        m = m_mean + j * row_dm
        for k in range(-8, 9):
            a = n_t + (pitch / 2 if j % 2 else 0.0) + k * pitch
            if math.hypot(a - n_t, m - m_mean) < zone - 0.01 and a > 0.2:
                tubes.append((a, m, j))
    r_b_hero = Q("sg.hero_bubble_radius", 0.0035, "")
    hero = sgW(n_t, m_mean - TUBE_R - r_b_hero, z_h)
    bm = Mesh("boiling_bubbles", [om["bubble"]])
    placed = []

    def add_bubble(c, r):
        bm.revolve(L3.arc(0.0, r, -90, 90, 10), 20, (c.x, c.y, c.z), 0)

    add_bubble(hero, r_b_hero)
    placed.append((hero, r_b_hero))
    n_target = int(Q("handoff.bubble_count", 150, "number of static bubbles on the tubes of the cluster"))
    tries = 0
    while len(placed) < n_target and tries < 4000:
        tries += 1
        a, m, j = rnd.choice([t for t in tubes if t[2] <= 1] if rnd.random() < 0.8 else tubes)
        r = 0.0004 + 0.0022 * rnd.random() ** 2.4
        ang = math.radians(rnd.uniform(-80, 80))            # around the direction facing the camera (-ELL)
        off = (TUBE_R + r * 0.85)
        c = sgW(a + off * math.sin(ang), m - off * math.cos(ang), z_h + rnd.gauss(0, 0.032))
        if any((c - q).length < r + rr + 0.0003 for q, rr in placed):
            continue
        add_bubble(c, r)
        placed.append((c, r))
    bm.finish("detail", smooth=True)
    return {"points": {"handoff_1": HANDOFF.copy()}}


# ---------------------------------------------------------------------------
# Main steam and feedwater lines (4 + 4), isolation valve of loop 1, containment penetrations
# ---------------------------------------------------------------------------
STEAM_OD = PL("main_steam.pipe_od")
STEAM_WALL = PL("main_steam.pipe_wall")


def line_offsets():
    """Turbine building entries of the 4 lines: loop 1 exactly at plant.json, the others spread along y."""
    ms, fw = PL("site.connections.main_steam_entry"), PL("site.connections.feedwater_exit")
    steam = [Vector(ms)] + [Vector((ms[0], ms[1] + Q("lines.steam_y_step", 4.0, "y spacing of the main steam entries") * k, ms[2])) for k in (1, 2, 3)]
    fyk = Q("lines.feedwater_y_others", [8.0, 12.0, -10.0], "y of the feedwater lines of loops 2, 3, 4 at the turbine building")
    feed = [Vector(fw)] + [Vector((fw[0], y, fw[2])) for y in fyk]
    return steam, feed


def fw_nozzle_end(d, az):
    return rotated(sgW(Q("sg.fw_nozzle_end_s", 3.13, "outer end of the feedwater nozzle forging, distance from the SG axis"), 0, d["z_fw"]), az)


def steam_route(k, d):
    steam, _ = line_offsets()
    az = LOOP_AZ[k - 1]
    noz = rotated(sgW(0, 0, d["z_noz_top"]), az)
    zl = Q("lines.steam_lane_z", 22.5, "height of the first main steam run (others 1 m higher each)") + 1.0 * (k - 1)
    x_v = Q("lines.steam_drop_x", 36.0, "x of the vertical drop to the isolation valve")
    e = steam[k - 1]
    return [noz, Vector((noz.x, noz.y, zl)), Vector((x_v, e.y, zl)), Vector((x_v, e.y, e.z)), e]


def feed_route(k, d):
    _, feed = line_offsets()
    az = LOOP_AZ[k - 1]
    ne = fw_nozzle_end(d, az)
    rx, ry = fw_riser_xy()
    q = rotated(Vector((rx, ry, d["z_fw"])), az)
    e = feed[k - 1]
    if k == 1:
        return [e, Vector((rx, ry, e.z)), Vector((rx, ry, d["z_fw"])), ne]
    x_d = Q("lines.feedwater_drop_x", 23.8, "x of the vertical drop of the feedwater lines 2-4, between the buildings")
    return [e, Vector((x_d, e.y, e.z)), Vector((x_d, e.y, d["z_fw"])), q, ne]


def wall_crossing(pts):
    """First point where the polyline goes from inside to outside the containment outer radius (plan), with the direction."""
    for a, b in zip(pts, pts[1:]):
        ra, rb = math.hypot(a.x, a.y), math.hypot(b.x, b.y)
        if ra < CONT_RO <= rb:
            t = (CONT_RO - ra) / max(rb - ra, 1e-9)
            return a.lerp(b, t), (b - a).normalized()
    return None, None


def build_lines(mats, om):
    d = sg_dims()
    out_paths = {}
    insul = om["insul"]
    mp = {"steel_dark": insul, "cut": mats["cut"], "steel_clad": mats["steel_clad"]}
    face_h = -ELL
    keep, rem = Mesh("lines_kept", [insul, om["pipe_paint"], mats["steel_structure"]]), Mesh("lines_sector", [insul, om["pipe_paint"], mats["steel_structure"]])
    steam_k = {}
    for k in (1, 2, 3, 4):
        sr, fr = steam_route(k, d), feed_route(k, d)
        steam_k[k] = sr
        for kind, route, r_out, wall in (("steam", sr, STEAM_OD / 2 + 0.04, 0.0), ("feed", fr, PL("condensate_feedwater.feedwater_line_id") / 2 + 0.06, 0.0)):
            if k == 1:
                r_in = (STEAM_OD / 2 - STEAM_WALL) if kind == "steam" else PL("condensate_feedwater.feedwater_line_id") / 2
                pipe = BL.Pipe(f"{kind}_line_loop1", route, 1.2 if kind == "steam" else 0.9, r_in, r_out, face_h)
                if kind == "feed":  # last leg: same vertical cut plane as the SG nozzle (plane through the axis, removed side -ELL)
                    n_tail = int(round(3.3 / BL.STEP))
                    for i in range(len(pipe.pts) - n_tail, len(pipe.pts)):
                        pipe.u[i] = (face_h - pipe.tang[i] * face_h.dot(pipe.tang[i])).normalized()
                ob = pipe.build({"steel_dark": insul, "cut": mats["cut"], "steel_clad": mats["steel_clad"]})
                put(ob, MOD, "interior")
                out_paths[f"{kind}_line_loop1"] = pipe.pts
            else:
                pts, _ = fillet_polyline(route, 1.2 if kind == "steam" else 0.9, 0.12)
                cp0, _cd0 = wall_crossing(route)
                m_ = rem if (cp0 is not None and CUT_AZ0 < math.degrees(math.atan2(cp0.y, cp0.x)) < CUT_AZ1) else keep
                m_.tube(pts, r_out, 28, 0)
            cp, cd = wall_crossing(route)
            if cp is not None:  # penetration sleeve: thick steel collar on the wall outer face
                az_c = math.degrees(math.atan2(cp.y, cp.x))
                tgt = rem if CUT_AZ0 < az_c < CUT_AZ1 else keep
                tgt.cyl(cp - cd * 0.3, r_out + 0.22, 0.9, 32, 2, (cd.x, cd.y, cd.z))
                tgt.cyl(cp + cd * 0.55, r_out + 0.12, 0.18, 32, 2, (cd.x, cd.y, cd.z))
    keep.finish("exterior_kept", bevel=0.0)
    rem.finish("exterior_removable", bevel=0.0)

    # loop 1 isolation valve (MSIV): half body around the cut pipe, flanges, actuator behind the pipe
    msiv = Vector(PL("main_steam.msiv_point"))
    r_in = STEAM_OD / 2 - STEAM_WALL
    vm = Mesh("msiv_loop1", [mats["steel_dark"], mats["cut"], mats["steel_clad"]])
    vm2 = Mesh("msiv_actuator", [mats["steel_dark"], om["paint_red"]])
    body = [msiv + Vector((x, 0, 0)) for x in [i * 0.05 - 0.7 for i in range(29)]]
    tang = [Vector((1, 0, 0))] * len(body)
    for xr, rr, ln in ((0.0, 0.62, 1.4), (-0.78, 0.5, 0.16), (0.78, 0.5, 0.16)):
        c0 = msiv + Vector((xr - ln / 2, 0, 0))
        pts_ = [c0 + Vector((i * ln / 8, 0, 0)) for i in range(9)]
        ob = L3.half_pipe(f"msiv_part_{xr}", pts_, [Vector((1, 0, 0))] * 9, [Z_AXIS.copy()] * 9, r_in, STEAM_OD / 2 + 0.04 + rr - 0.36, side=32)
        for m_ in (mats["steel_dark"], mats["cut"], mats["steel_clad"]):
            ob.data.materials.append(m_)
        smooth_sharp(ob)
        put(ob, MOD, "interior")
    side = Vector((0, 1.0, 0))
    vm2.cyl(msiv + Vector((0, 0.35, 0.0)), 0.5, 1.5, 32, 0)                      # bonnet on the north half of the body
    for sx in (-0.35, 0.35):                                                    # yoke posts
        vm2.cyl(msiv + Vector((sx, 0.45, 1.4)), 0.07, 1.9, 12, 0)
    vm2.cyl(msiv + Vector((0, 0.35, 3.2)), 0.62, 2.4, 32, 0)                    # hydraulic actuator
    vm2.cyl(msiv + Vector((0, 0.35, 5.5)), 0.66, 0.35, 32, 1)                   # red cap
    vm2.cyl(msiv + Vector((-0.2, 1.7, 3.0)), 0.3, 2.2, 24, 0, (1, 0, 0))        # accumulator
    vm2.tube([msiv + Vector((0, 0.35, 4.2)), msiv + Vector((0, 1.7, 4.2)), msiv + Vector((0, 1.7, 3.2))], 0.05, 8, 0)
    vm2.finish("interior", bevel=0.02)
    sp, fp = out_paths["steam_line_loop1"], out_paths["feed_line_loop1"]
    sp[0], sp[-1] = steam_route(1, d)[0], steam_route(1, d)[-1]
    fp[0], fp[-1] = feed_route(1, d)[0], feed_route(1, d)[-1]
    return {"paths": {"main_steam_line": sp, "_feedwater_line": fp},
            "points": {"main_steam_entry": sp[-1].copy(), "feedwater_exit": fp[0].copy(), "main_steam_nozzle_end": sp[0].copy()}}


# ---------------------------------------------------------------------------
# Other buildings of the nuclear island (auxiliary, control, fuel, diesel)
# ---------------------------------------------------------------------------
def cladding_material():
    """Painted metal cladding: vertical panel joints every 1.5 m, horizontal bands every 4 m, subtle tone variation."""
    m = principled("nuc_cladding", C.P("plant")["exterior"]["cladding"], 0.55, 0.5)
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links
    b = N["Principled BSDF"]
    base = hex_lin(C.P("plant")["exterior"]["cladding"])
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    Lk.new(tc.outputs["Object"], sep.inputs[0])

    def stripe(src, period, width):
        dv = N.new("ShaderNodeMath"); dv.operation = "DIVIDE"; dv.inputs[1].default_value = period
        Lk.new(src, dv.inputs[0])
        fr = N.new("ShaderNodeMath"); fr.operation = "FRACT"
        Lk.new(dv.outputs[0], fr.inputs[0])
        lt = N.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = width
        Lk.new(fr.outputs[0], lt.inputs[0])
        return lt
    add = N.new("ShaderNodeMath"); add.operation = "ADD"
    Lk.new(sep.outputs["X"], add.inputs[0]); Lk.new(sep.outputs["Y"], add.inputs[1])
    v = stripe(add.outputs[0], 1.5, 0.012)
    h = stripe(sep.outputs["Z"], 4.0, 0.01)
    both = N.new("ShaderNodeMath"); both.operation = "MAXIMUM"
    Lk.new(v.outputs[0], both.inputs[0]); Lk.new(h.outputs[0], both.inputs[1])
    noise = N.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 0.4
    Lk.new(tc.outputs["Object"], noise.inputs["Vector"])
    mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs["A"].default_value = (*[c * 0.9 for c in base], 1)
    mx.inputs["B"].default_value = (*[c * 1.12 for c in base], 1)
    Lk.new(noise.outputs["Fac"], mx.inputs["Factor"])
    mx2 = N.new("ShaderNodeMix"); mx2.data_type = "RGBA"
    mx2.inputs["B"].default_value = (*[c * 0.45 for c in base], 1)
    Lk.new(both.outputs[0], mx2.inputs["Factor"])
    Lk.new(mx.outputs["Result"], mx2.inputs["A"])
    Lk.new(mx2.outputs["Result"], b.inputs["Base Color"])
    return m


def building_list():
    return PL("site.other_buildings")


def aux_interior(m, x0, x1, y0, y1, z0, z1, t, plinth):
    """Valve house interior: dark floor, three concrete slabs (openings where the steam lines drop), edge columns and beams,
    two partition walls, a few tanks, and supports / hangers under the steam and feedwater runs. Materials: 1 concrete, 3 frame, 4 plate."""
    xa, xb, ya, yb = x0 + t, x1 - t, y0 + t, y1 - t
    m.box_xyz(xa, xb, ya, yb, z0 + plinth, z0 + plinth + 0.08, 4)
    ths = 0.7
    z_slabs = [GRADE_Z + 8.6, GRADE_Z + 17.0, GRADE_Z + 23.5]
    hole_x = (Q("lines.steam_drop_x", 36.0, "") - 2.6, Q("lines.steam_drop_x", 36.0, "") + 2.6)
    steam, feed = line_offsets()
    ys = [e.y for e in steam]
    hole_y = (min(ys) - 2.5, max(ys) + 2.5)
    for i, zs in enumerate(z_slabs):
        if i == 0:
            m.box_xyz(xa, xb, ya, yb, zs, zs + ths, 8)
            m.box_xyz(xa, xb, ya, ya + 0.5, zs - 0.7, zs, 8)
        else:  # upper floors only cover the north rooms: the pipe corridor stays open to the south cameras
            y_s = hole_y[1] + 0.5
            m.box_xyz(xa, xb, y_s, yb, zs, zs + ths, 8)
            m.box_xyz(xa, xb, y_s, y_s + 0.5, zs - 0.7, zs, 8)
    # columns on the south and north edges
    wx = x1 - x0
    for xx in (x0 + 1.6, x0 + 9.0, x0 + wx - 9.0, x1 - 1.6):
        for yy in (ya + 0.55, yb - 0.55):
            m.box_xyz(xx - 0.35, xx + 0.35, yy - 0.35, yy + 0.35, z0 + plinth, z_slabs[2] + ths if yy > 0 else z_slabs[1], 8)
    # partition walls between rooms, kept out of the pipe corridor
    for xw in (x0 + 8.0, x0 + wx - 8.0):
        m.box_xyz(xw - 0.25, xw + 0.25, ya, hole_y[0] - 1.0, z0 + plinth, z_slabs[1], 8)
        m.box_xyz(xw - 0.25, xw + 0.25, hole_y[1] + 4.0, yb, z0 + plinth, z_slabs[2], 8)
    # tanks in the south rooms
    for xx, yy, rr, hh in ((x0 + 4.5, ya + 9.0, 1.6, 5.0), (x1 - 4.5, ya + 14.0, 1.3, 4.0)):
        m.cyl((xx, yy, z0 + plinth + 0.08), rr, hh, 32, 3)
        m.cyl((xx, yy, z0 + plinth + 0.08 + hh), rr * 0.5, 0.6, 24, 3)
    # supports under the steam runs (stools on slab B), hangers over the feedwater runs (rods from slab B)
    zb = z_slabs[0]
    for e in steam:
        z_pipe = e.z - STEAM_OD / 2 - 0.04
        for xs in (42.0, 47.0, 51.0):
            m.box_xyz(xs - 0.25, xs + 0.25, e.y - 0.3, e.y + 0.3, zb + ths, z_pipe - 0.1, 3)
            m.box_xyz(xs - 0.4, xs + 0.4, e.y - 0.45, e.y + 0.45, z_pipe - 0.1, z_pipe, 3)
    for e in feed:
        for xs in (30.0, 41.0, 46.0, 50.0):
            for sy in (-0.28, 0.28):
                m.cyl((xs, e.y + sy, e.z + 0.3), 0.04, zb - e.z - 0.3, 8, 3)
            m.box_xyz(xs - 0.3, xs + 0.3, e.y - 0.4, e.y + 0.4, e.z + 0.2, e.z + 0.32, 3)


def build_building(b, mats, om, cm, rng):
    """Industrial building: plinth, cladding, parapet, louvres, doors, lit windows, roof equipment. Returns (kept Mesh, removable Mesh)."""
    name = b["name"]
    x0, x1, y0, y1, h = b["x0"], b["x1"], b["y0"], b["y1"], b["h"]
    z0, z1 = GRADE_Z, GRADE_Z + h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    wx, wy = x1 - x0, y1 - y0
    # materials: 0 cladding, 1 concrete, 2 roof, 3 steel, 4 dark (louvres, doors), 5 warm window, 6 dark glass, 7 red
    ms = [cm, om["concrete"], mats["roof"], om["frame"], om["plate"], mats["window_warm"], om["glass_dark"], om["paint_red"], om["floor"]]
    keep, rem = Mesh(f"{name}_kept", ms), Mesh(f"{name}_removable", ms)
    opened = (name == "auxiliary")  # the steam and feedwater lines run through it: south wall and roof lift off with the cutaway
    t = 0.7
    plinth = 1.1
    # plinth and walls
    keep.box_xyz(x0 - 0.15, x1 + 0.15, y0 - 0.15, y1 + 0.15, z0 - 0.5, z0 + plinth, 1)
    if opened:
        keep.box_xyz(x0, x1, y1 - t, y1, z0 + plinth, z1, 0)            # north wall
        keep.box_xyz(x0, x0 + t, y0, y1, z0 + plinth, z1, 0)           # west wall
        keep.box_xyz(x1 - t, x1, y0, y1, z0 + plinth, z1, 0)           # east wall
        rem.box_xyz(x0 + t, x1 - t, y0, y0 + t, z0 + plinth, z1, 0)    # south wall
        rem.box_xyz(x0, x1, y0, y1, z1 - 0.6, z1, 2)                   # roof slab
        aux_interior(keep, x0, x1, y0, y1, z0, z1, t, plinth)
    else:
        keep.box_xyz(x0, x1, y0, y1, z0 + plinth, z1 - 0.6, 0)
        keep.box_xyz(x0, x1, y0, y1, z1 - 0.6, z1, 2)
    roof = rem if opened else keep
    # parapet and coping
    for (a0, a1, b0, b1) in ((x0, x1, y0, y0 + 0.45), (x0, x1, y1 - 0.45, y1), (x0, x0 + 0.45, y0, y1), (x1 - 0.45, x1, y0, y1)):
        roof.box_xyz(a0, a1, b0, b1, z1, z1 + 1.1, 0)
    roof.box_xyz(x0 - 0.1, x1 + 0.1, y0 - 0.1, y0 + 0.55, z1 + 1.1, z1 + 1.2, 1)
    # south face (toward the film cameras): louvre panels, doors, windows. Facade items sit on the wall plane y0
    wall = rem if opened else keep
    n_lv = max(2, int(wx // 9))
    lv_z = z0 + plinth + 0.8
    for i in range(n_lv):
        px = x0 + wx * (i + 0.5) / n_lv
        if name == "control":
            continue
        wall.box((px, y0 - 0.06, lv_z + 2.0), (3.2, 0.14, 4.0), 4)
        for k in range(14):
            wall.box((px, y0 - 0.2, lv_z + 0.25 + k * 0.27), (3.0, 0.26, 0.05), 3, 0)
    # personnel doors with frames
    for i in range(2 if wx > 20 else 1):
        px = x0 + (3.5 if i == 0 else wx - 3.5)
        wall.box((px, y0 - 0.05, z0 + plinth + 1.2), (1.5, 0.12, 2.4), 3)
        wall.box((px, y0 - 0.1, z0 + plinth + 1.1), (1.2, 0.1, 2.2), 4)
        wall.box((px, y0 - 0.5, z0 + plinth + 0.05), (2.4, 1.2, 0.15), 1)   # step
    if name == "diesel":
        for i in range(4):  # roll-up doors
            px = x0 + wx * (i + 0.5) / 4
            wall.box((px, y0 - 0.08, z0 + plinth + 2.2), (4.6, 0.14, 4.4), 3)
            for k in range(11):
                wall.box((px, y0 - 0.16, z0 + plinth + 0.4 + k * 0.38), (4.4, 0.06, 0.12), 4)
    if name in ("control", "fuel", "auxiliary") and h > 20:
        # ribbon windows: long dark glass bands with some warm lit sections
        for zr in (z0 + 4.2, z0 + 9.0, z0 + 13.8) if name == "control" else (z0 + 6.0,):
            n_w = int(wx // 3.0)
            for i in range(n_w):
                px = x0 + 1.5 + i * 3.0
                if px > x1 - 1.5:
                    break
                lit = rng.random() < 0.28
                wall.box((px, y0 - 0.06, zr), (2.4, 0.1, 1.5), 5 if lit else 6)
    # rooftop equipment
    ntop = {"auxiliary": 5, "control": 4, "fuel": 3, "diesel": 3}.get(name, 3)
    for i in range(ntop):
        rx = x0 + 3 + rng.random() * (wx - 6)
        ry = y0 + 3 + rng.random() * (wy - 6)
        roof.box((rx, ry, z1 + 1.1 + 0.9), (rng.uniform(2.5, 5.0), rng.uniform(2.0, 3.5), 1.8), 3, rng.choice([0, 90]))
        roof.box((rx, ry, z1 + 1.1 + 1.9), (1.2, 1.2, 0.3), 4)
    if name in ("diesel", "auxiliary"):
        for i in range(2 if name == "diesel" else 1):
            sx = x0 + wx * (0.3 + 0.4 * i)
            sy = y1 - 5
            roof.cyl((sx, sy, z1 + 1.1), 0.7 if name == "diesel" else 1.3, 9.0 if name == "diesel" else 14.0, 24, 3)
            roof.cyl((sx, sy, z1 + 1.1 + (9.0 if name == "diesel" else 14.0)), 0.8 if name == "diesel" else 1.45, 0.25, 24, 4)
    # roof railing along the south edge (inside the parapet) and a stair tower stub on the east side
    railing(roof, [Vector((x0 + 1.5, y0 + 1.2, z1 + 1.2)), Vector((x1 - 1.5, y0 + 1.2, z1 + 1.2))], 3, h=1.0, post_step=2.0)
    keep.box_xyz(x1, x1 + 3.2, cy - 2.2, cy + 2.2, z0 + plinth, z0 + plinth + 6.0, 0)  # stair/lock annex
    keep.box_xyz(x1, x1 + 3.3, cy - 2.3, cy + 2.3, z0 + plinth + 6.0, z0 + plinth + 6.2, 2)
    return keep, rem


def build_buildings(mats, om):
    cm = cladding_material()
    rng = random.Random(Q("buildings.seed", 3, "seed of the roof equipment and lit windows"))
    for b in building_list():
        keep, rem = build_building(b, mats, om, cm, rng)
        keep.finish("exterior_kept", bevel=0.04, sharp=40)
        if len(rem.bm.faces):
            rem.finish("exterior_removable", bevel=0.04, sharp=40)
        else:
            rem.bm.free()


# ---------------------------------------------------------------------------
# Stage (stills only): sky, ground, cameras, lights
# ---------------------------------------------------------------------------
def sky_world(sun_az=-150.0, sun_el=6.0, strength=1.0):
    """Blue hour world: dark zenith, cool horizon band, warm glow toward the low sun (palette plant.sky)."""
    sky = C.P("plant")["sky"]
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    n, ln = w.node_tree.nodes, w.node_tree.links
    bg = n["Background"]
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    ln.new(tc.outputs["Generated"], sep.inputs[0])
    mr = n.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.0, 0.85
    mr.clamp = True
    ln.new(sep.outputs["Z"], mr.inputs["Value"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*hex_lin(sky["horizon"]), 1)
    ramp.color_ramp.elements[1].color = (*hex_lin(sky["zenith"]), 1)
    ln.new(mr.outputs["Result"], ramp.inputs["Fac"])
    sd = Vector((math.cos(math.radians(sun_el)) * math.cos(math.radians(sun_az)), math.cos(math.radians(sun_el)) * math.sin(math.radians(sun_az)),
                 math.sin(math.radians(sun_el))))
    dot = n.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = sd
    ln.new(tc.outputs["Generated"], dot.inputs[0])
    pw = n.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 6.0
    cl = n.new("ShaderNodeMath"); cl.operation = "MAXIMUM"; cl.inputs[1].default_value = 0.0
    ln.new(dot.outputs["Value"], cl.inputs[0])
    ln.new(cl.outputs[0], pw.inputs[0])
    glow = n.new("ShaderNodeMix"); glow.data_type = "RGBA"; glow.blend_type = "ADD"
    glow.inputs["B"].default_value = (*[c * 0.9 for c in hex_lin(sky["sun_glow"])], 1)
    ln.new(pw.outputs[0], glow.inputs["Factor"])
    ln.new(ramp.outputs["Color"], glow.inputs["A"])
    ln.new(glow.outputs["Result"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    bpy.context.scene.world = w
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 2.6
    sun.angle = math.radians(2.0)
    sun.color = hex_lin(C.P("plant")["sun"]["color"])[:3]
    sob = bpy.data.objects.new("sun", sun)
    bpy.context.scene.collection.objects.link(sob)
    sob.rotation_euler = (-sd).to_track_quat("-Z", "Y").to_euler()
    fill = bpy.data.lights.new("moon_fill", "SUN")  # cool sky fill from the camera side, so shaded faces keep their shape
    fill.energy, fill.angle, fill.color = 0.55, math.radians(25), (0.55, 0.68, 1.0)
    fob = bpy.data.objects.new("moon_fill", fill)
    bpy.context.scene.collection.objects.link(fob)
    fd = Vector((math.cos(math.radians(-80)) * 0.8, math.sin(math.radians(-80)) * 0.8, 0.6))
    fob.rotation_euler = (-fd).to_track_quat("-Z", "Y").to_euler()
    return w


def stage_ground(mats):
    """Ground ring around the reactor building with a vertical excavation wall (seen where the shell sector is removed)."""
    gm = C.concrete("stage_ground", "#2A323A", scale=0.02, rough=0.95, variation=0.25)
    m = Mesh("stage_ground", [gm, mats["cut"]])
    m.revolve([(CONT_RO + 4.0, BASE_TOP), (CONT_RO + 4.0, GRADE_Z), (2500.0, GRADE_Z), (2500.0, BASE_TOP)], 192, (0, 0, 0), 0)
    m.finish("stage", smooth=False)


def stage_street(mats, cam_xy):
    """Road in front of the camera with a dashed center line and a row of lamp posts (stills only)."""
    y = cam_xy[1] - 3.0
    road = principled("stage_road", "#2B323A", 0.0, 0.8)
    line = principled("stage_line", C.PLANT["exterior"]["road_line"], 0.0, 0.7)
    m = Mesh("stage_road", [road, mats["window_warm"], om_cache["steel"], line])
    m.box((cam_xy[0], y, GRADE_Z + 0.02), (500.0, 8.0, 0.04), 0)
    for k in range(-24, 25):
        m.box((cam_xy[0] + k * 8.0, y, GRADE_Z + 0.05), (3.0, 0.15, 0.02), 3)
    for k in range(-6, 7):
        if k == 0:
            continue
        x = cam_xy[0] + k * 30.0 + 11.0
        m.cyl((x, y + 7.0, GRADE_Z), 0.1, 9.0, 8, 2)
        m.box((x, y + 6.2, GRADE_Z + 9.0), (1.6, 0.35, 0.18), 1)
    m.finish("stage", smooth=False)


om_cache = {}


def make_camera(loc, target, lens, name="cam"):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 36.0
    cd.clip_start, cd.clip_end = 0.02, 6000.0
    ob = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = Vector(loc)
    L3.look_at(ob, target)
    bpy.context.scene.camera = ob
    return ob


def orbit(target, az, el, dist):
    a, e = math.radians(az), math.radians(el)
    return Vector(target) + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist


# ---------------------------------------------------------------------------
# Module entry points
# ---------------------------------------------------------------------------
def prepare():
    """Options of build_loop.build_scene() needed by this module. Call BEFORE build_loop.build_scene()."""
    BL.OPTS.update(streams=False, detailed_secondary=True, front_row=True,
                   hi_res_zone=(HANDOFF_XY[0], HANDOFF_XY[1], Q("handoff.hi_res_radius", 0.085, "plan radius of the smooth tube cluster around handoff_1")))


def load_primary():
    with open(os.path.join(C.ROOT, "data", "primary", "loop_paths.json")) as fh:
        lp = json.load(fh)["segments"]
    with open(os.path.join(C.ROOT, "data", "primary", "molecule_path.json")) as fh:
        mp = json.load(fh)
    return lp, mp


def handoff_point(lp):
    """handoff_1: 30 % of the arclength of the sg_tubes segment (frozen primary outputs)."""
    pts = [Vector(p) for p in lp["sg_tubes"]]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    s = 0.3 * cum[-1]
    for i in range(1, len(pts)):
        if cum[i] >= s:
            return pts[i - 1].lerp(pts[i], (s - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-12))
    return pts[-1]


def fuel_insert_point(mp):
    """Position of the primary molecule at mid-height of the active core."""
    z0 = G("core.active_bottom_z") + 0.5 * G("core.active_height")
    core_i = mp["segment_names"].index("core")
    S = mp["samples"]
    for a, b in zip(S, S[1:]):
        if a[6] == core_i and a[3] < z0 <= b[3]:
            w = (z0 - a[3]) / (b[3] - a[3])
            return Vector([a[i] + (b[i] - a[i]) * w for i in (1, 2, 3)])
    raise RuntimeError("molecule never crosses mid core")


_LP, _MP = load_primary()
HANDOFF = handoff_point(_LP)
HANDOFF_XY = (HANDOFF.x, HANDOFF.y)
FUEL_INSERT = fuel_insert_point(_MP)

STEPS = []
SEGMENT_ORDER = ["sg_bundle", "sg_separators", "sg_dryers", "sg_steam_outlet", "main_steam_line", "sg_feedwater", "sg_downcomer", "core_subchannel"]
POINT_ORDER = ["fuel_insert", "handoff_1", "m2_start", "main_steam_entry", "feedwater_exit"]


def write_outputs(res):
    paths, pts = res["paths"], dict(res["points"])
    pts["handoff_1"] = HANDOFF.copy()
    segs = {k: paths[k] for k in SEGMENT_ORDER if k in paths}
    point_out = {k: pts[k] for k in POINT_ORDER if k in pts}
    path = C.write_paths(MOD, segs, point_out)
    with open(path) as fh:
        out = json.load(fh)
    names = [k for k in SEGMENT_ORDER if k in out["segments"]]
    gaps = []
    for a, b in (("sg_bundle", "sg_separators"), ("sg_separators", "sg_dryers"), ("sg_dryers", "sg_steam_outlet"), ("sg_steam_outlet", "main_steam_line"),
                 ("sg_feedwater", "sg_downcomer")):
        pa, pb = Vector(out["segments"][a][-1]), Vector(out["segments"][b][0])
        gaps.append((a, b, round((pa - pb).length * 1000, 3)))
    close = (Vector(out["segments"]["sg_downcomer"][-1]) - Vector(out["points"]["m2_start"])).length * 1000
    print("[nuclear] path gaps (mm):", gaps, "downcomer end to m2_start:", round(close, 3), "mm")
    ends = (Vector(out["segments"]["main_steam_line"][-1]) - Vector(PL("site.connections.main_steam_entry"))).length * 1000
    ends2 = (Vector(out["segments"]["sg_feedwater"][0]) - Vector(PL("site.connections.feedwater_exit"))).length * 1000
    print("[nuclear] connection errors (mm): steam", round(ends, 3), "feedwater", round(ends2, 3))


def build(mats, om=None, only=None):
    """Add the nuclear island to the current scene (which holds build_loop.build_scene() built after prepare())."""
    t0 = time.time()
    om = om or own_materials(mats)
    out = {"paths": {}, "points": {}}
    for name, fn in STEPS:
        if only and name not in only:
            continue
        t1 = time.time()
        res = fn(mats, om)
        if isinstance(res, dict):
            out["paths"].update(res.get("paths", {}))
            out["points"].update(res.get("points", {}))
        print(f"[nuclear] {name}: {time.time() - t1:.1f} s")
    assemble_paths(out)
    print(f"[nuclear] build total {time.time() - t0:.1f} s")
    return out


def assemble_paths(out):
    """Feedwater line + nozzle + feedring + J-tube (sg_feedwater), then the downcomer back to m2_start (sg_downcomer)."""
    paths, pts = out["paths"], out["points"]
    if "_feedwater_line" not in paths or "sg_bundle" not in paths:
        return
    d = sg_dims()
    line = paths.pop("_feedwater_line")
    r_r = d["r_ring"]
    ro_r = d["id_ring"] / 2 + 0.03
    a_j = math.radians(8.0)
    u = lambda r_, a_, z_: sgW(r_ * math.cos(a_), r_ * math.sin(a_), z_)  # noqa: E731
    zt = d["z_fw"] + ro_r - 0.02
    feed = list(line)
    feed.append(u(r_r, 0.0, d["z_fw"]))
    for k in range(1, 6):  # along the ring from the tee to the J-tube foot
        feed.append(u(r_r, a_j * k / 5, d["z_fw"]))
    feed += [u(r_r, a_j, zt), u(r_r, a_j, zt + 0.42)]
    for k in range(1, 12):
        th = math.pi * k / 12
        feed.append(u(r_r - 0.1 + 0.1 * math.cos(th), a_j, zt + 0.42 + 0.1 * math.sin(th)))
    feed += [u(r_r - 0.2, a_j, zt + 0.42), u(r_r - 0.2, a_j, zt + 0.12)]
    paths["sg_feedwater"] = feed
    # downcomer: through the annulus between wrapper and shell, under the wrapper, along the tubesheet, up in front of the tube
    r_wo = d["r_w_in"] + d["t_w"]
    phi = math.radians(3.0)

    def r_mid(z):
        if z >= BL.SG_Z_CONE1:
            r_s = d["r_up_in"]
        elif z <= BL.SG_Z_CONE0:
            r_s = d["r_low_in"]
        else:
            r_s = lerp(d["r_low_in"], d["r_up_in"], (z - BL.SG_Z_CONE0) / (BL.SG_Z_CONE1 - BL.SG_Z_CONE0))
        return min(r_r - 0.2, 0.5 * (r_wo + r_s))
    z_top = feed[-1].z
    z_bot = d["z_w0"] - 0.12
    down = [feed[-1]]
    n_z = 40
    for i in range(1, n_z + 1):
        z = z_top + (z_bot - z_top) * i / n_z
        down.append(u(r_mid(z), phi, z))
    z_ts = BL.SG_Z_TS1 + 0.14
    m2 = pts["m2_start"]
    n_t = (m2 - SG_C).dot(NRM)
    m_front = (m2 - SG_C).dot(ELL)
    r_end = r_mid(z_bot)
    down += [sgW(r_end * math.cos(phi), r_end * math.sin(phi), z_ts), sgW(1.5, m_front, z_ts), sgW(n_t, m_front, z_ts), sgW(n_t, m_front, lerp(z_ts, m2.z, 0.5)), m2.copy()]
    paths["sg_downcomer"] = down


def step(name):
    def deco(fn):
        STEPS.append((name, fn))
        return fn
    return deco


@step("containment")
def _s_containment(mats, om):
    build_containment(mats, om)
    build_hatch_and_airlock(mats, om)


@step("sg_secondary")
def _s_sg(mats, om):
    return build_sg_secondary(mats, om)


@step("fuel_insert")
def _s_fuel(mats, om):
    return build_fuel_insert(mats, om)


@step("handoff1")
def _s_handoff(mats, om):
    return build_handoff(mats, om)


@step("lines")
def _s_lines(mats, om):
    return build_lines(mats, om)


@step("buildings")
def _s_buildings(mats, om):
    build_buildings(mats, om)


@step("loops")
def _s_loops(mats, om):
    build_other_loops(mats, om)
    build_pressurizer(mats, om)
    build_deck_and_walls(mats, om)


# ---------------------------------------------------------------------------
# Stills
# ---------------------------------------------------------------------------
OTHER_LOOP_PARTS = ["sg_loop", "pump_loop", "pipes_loop", "supports_loop", "pressurizer", "surge_line", "deck", "compartment_walls"]


def still_views():
    return {
        "exterior": dict(world="sky", target=(8, -20, 20), az=-80.0, el=1.7 / 250.0, dist=250.0, lens=50.0, hide=[], sun=True, rig=None,
                         street=True, shift_y=0.04),
        "sg_secondary": dict(world="studio", target=(11.0, 0.0, 16.6), az=-135.0, el=9.0, dist=17.5, lens=50.0,
                             hide=["nuclear_exterior_kept", "nuclear_exterior_removable"], hide_obj=OTHER_LOOP_PARTS,
                             rig=dict(scale=0.6, gain=1.8)),
        "fuel": dict(world="studio", target=(FUEL_INSERT.x, FUEL_INSERT.y, FUEL_INSERT.z + 0.004), az=-80.0, el=12.0, dist=0.21, lens=120.0,
                     only=["nuclear_detail"], rig=dict(scale=0.012, gain=1.0)),
        "handoff1": dict(world="studio", target=(HANDOFF.x - ELL.x * 0.045, HANDOFF.y - ELL.y * 0.045, HANDOFF.z), az=-135.0, el=6.0, dist=0.34, lens=100.0,
                         hide_obj=OTHER_LOOP_PARTS, rig=dict(scale=0.012, gain=1.0), hide=["nuclear_exterior_kept", "nuclear_exterior_removable"]),
        "cutaway": dict(world="sky", target=(4.0, -1.0, 13.0), az=-80.0, el=36.0, dist=160.0, lens=62.0, hide=["nuclear_exterior_removable"], sun=True,
                        rig=dict(scale=4.0, gain=1.0)),
        "steam_line": dict(world="sky", target=(33.0, -6.0, 15.0), az=-95.0, el=30.0, dist=115.0, lens=55.0, hide=["nuclear_exterior_removable"], rig=dict(scale=2.6, gain=1.9)),
    }


def finish_scene(still, mats):
    cfg = dict(still_views()[still])
    if arg("--cam"):  # debug camera: tx,ty,tz,az,el,dist,lens
        v = [float(x) for x in arg("--cam").split(",")]
        cfg.update(target=tuple(v[:3]), az=v[3], el=v[4], dist=v[5], lens=v[6])
        cfg.pop("street", None)
    if arg("--gain"):
        cfg["rig"] = dict(cfg["rig"], gain=float(arg("--gain")))
    sc = bpy.context.scene
    C.setup_still(preview=PREVIEW, samples=int(arg("--samples", 64 if PREVIEW else 128)))
    for name in cfg.get("hide", []):
        if name in bpy.data.collections:
            bpy.data.collections[name].hide_render = True
    for ob in bpy.data.objects:
        if ob.name.startswith(tuple(cfg.get("hide_obj", ("\0",)))):
            ob.hide_render = True
        if cfg.get("only") and ob.type == "MESH" and not any(c.name in cfg["only"] for c in ob.users_collection):
            ob.hide_render = True
    if cfg["world"] == "sky":
        sky_world()
        stage_ground(mats)
        if cfg.get("street"):
            stage_street(mats, (cfg["target"][0] + 250 * math.cos(math.radians(cfg["az"])), cfg["target"][1] + 250 * math.sin(math.radians(cfg["az"]))))
    if "--debug-objs" in C.ARGS:
        for ob in bpy.data.objects:
            if ob.type == "MESH" and not ob.hide_render and not any(c.hide_render for c in ob.users_collection):
                print("[obj]", ob.name, [c.name for c in ob.users_collection], tuple(round(x, 1) for x in ob.dimensions))
    tgt = Vector(cfg["target"])
    if cfg.get("street"):
        loc = Vector((tgt.x + 250 * math.cos(math.radians(cfg["az"])), tgt.y + 250 * math.sin(math.radians(cfg["az"])), GRADE_Z + 1.7))
    else:
        loc = orbit(tgt, cfg["az"], cfg["el"], cfg["dist"])
    cfg["loc"] = loc
    cam = make_camera(loc, tgt, cfg["lens"])
    cam.data.shift_y = cfg.get("shift_y", 0.0)
    if cfg.get("rig"):
        L3.light_rig(tgt, cfg["az"], cfg["rig"]["scale"], loc, cfg["rig"]["gain"])
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            ob.visible_camera = False  # softboxes light the scene but never show in the image
    return cam


def show_paths(res, radius=0.012):
    """Debug: draw the exported centerlines as emissive tubes (--show-paths)."""
    em = C.emission("dbg_path", "#00FFB0", 12.0)
    for name, pts in res["paths"].items():
        if name.startswith("_"):
            continue
        m = Mesh("dbg_" + name, [em])
        m.tube(resample_uniform([Vector(p) for p in pts], 0.03), radius if name != "core_subchannel" else 0.0004, 8)
        m.finish("detail", smooth=False)


def main():
    t0 = time.time()
    still = arg("--still", "cutaway")
    prepare()
    BL.build_scene()
    mats = C.materials()
    om = own_materials(mats)
    om_cache["steel"] = mats["steel_structure"]
    res = build(mats, om)
    write_outputs(res)
    if "--dump-params" in C.ARGS:
        Q.dump()
    print(f"[nuclear] scene built in {time.time() - t0:.1f} s")
    if "--stats" in C.ARGS:
        dg = bpy.context.evaluated_depsgraph_get()
        tot = {"nuclear": 0, "loop1 base": 0}
        for ob in bpy.data.objects:
            if ob.type != "MESH":
                continue
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            me.calc_loop_triangles()
            n = len(me.loop_triangles)
            ev.to_mesh_clear()
            key = "nuclear" if any(c.name.startswith("nuclear_") for c in ob.users_collection) else "loop1 base"
            tot[key] += n
        print("[nuclear] evaluated triangles:", tot)
    if "--no-render" in C.ARGS and "--debug-objs" not in C.ARGS:
        return
    finish_scene(still, mats)
    if "--show-paths" in C.ARGS:
        show_paths(res, float(arg("--path-radius", 0.012)))
    if "--no-render" in C.ARGS:
        return
    out = os.path.join(C.ROOT, "out", "stills", f"nuclear_{still}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.context.scene.render.filepath = out
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[nuclear] rendered {out} in {time.time() - t1:.1f} s")


if __name__ == "__main__" or "--still" in C.ARGS or "--no-render" in C.ARGS:
    if not os.environ.get("NUCLEAR_NO_MAIN"):
        main()
