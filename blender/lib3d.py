"""Shared helpers for the loop 1 scene: colors, meshes, cutters, pipe sweeps, materials, render setup.

Imported by build_loop.py (Blender's Python). Art direction is the one of color_test.py.
"""
import json
import math
import os

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
Z_AXIS = Vector((0, 0, 1))

# ---------------------------------------------------------------------------
# Parameters added by this worker (blender/params.json, format {v, st, src})
# ---------------------------------------------------------------------------


class Params:
    """Reads blender/params.json; every call registers its default so the file can be regenerated."""

    def __init__(self, path):
        self.path = path
        self.file = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                self.file = json.load(fh)
        self.used = {}

    def __call__(self, key, default, src="", st="estimated"):
        entry = self.file.get(key)
        value = entry["v"] if isinstance(entry, dict) and "v" in entry else default
        self.used[key] = {"v": value, "st": (entry or {}).get("st", st), "src": (entry or {}).get("src", src)}
        return value

    def dump(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(dict(sorted(self.used.items())), fh, indent=1, ensure_ascii=False)
            fh.write("\n")


# ---------------------------------------------------------------------------
# Colors (same functions as color_test.py)
# ---------------------------------------------------------------------------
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


def make_temp_color(stops):
    def temp_color_lin(t):
        """Temperature 0..1 -> linear RGB, interpolated in OKLCH between the palette stops."""
        t = min(max(t, 0.0), 1.0)
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                w = (t - t0) / (t1 - t0)
                L0, C0, h0 = to_lch(lin_to_oklab(hex_lin(c0)))
                L1, C1, h1 = to_lch(lin_to_oklab(hex_lin(c1)))
                dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
                return oklab_to_lin(from_lch(L0 + (L1 - L0) * w, C0 + (C1 - C0) * w, h0 + dh * w))
        return hex_lin(stops[-1][1])
    return temp_color_lin


def smoothstep(a, b, x):
    if b == a:
        return 1.0 if x >= b else 0.0
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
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


def arc(cz, rad, a0, a1, n):
    """(r, z) points of a circle arc centered on the axis at height cz."""
    pts = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        r = rad * math.cos(a)
        pts.append((0.0 if abs(r) < 1e-9 else r, cz + rad * math.sin(a)))
    return pts


# ---------------------------------------------------------------------------
# Mesh builders
# ---------------------------------------------------------------------------
def revolve_bm(bm, prof, seg=256, origin=Vector((0, 0, 0)), ax=Z_AXIS,
               e1=Vector((1, 0, 0)), e2=Vector((0, 1, 0)), phase=0.0):
    """Revolve a closed (r, z) profile; points with r = 0 become poles."""
    rings = []
    for r, z in prof:
        if r < 1e-6:
            rings.append([bm.verts.new(origin + ax * z)])
        else:
            ring = []
            for k in range(seg):
                t = 2 * math.pi * (k + phase) / seg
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


def axis_frame(origin, ax):
    """Frame dict for revolve(): rotation axis ax (unit), e1 and e2 perpendicular."""
    ax = Vector(ax).normalized()
    e1 = Z_AXIS if abs(ax.z) < 0.9 else Vector((1, 0, 0))
    e1 = (e1 - ax * e1.dot(ax)).normalized()
    e2 = ax.cross(e1)
    return dict(origin=Vector(origin), ax=ax, e1=e1, e2=e2)


def tube_bm(bm, pts, radius, sides):
    """Sweep a circle along pts with parallel-transport frames. Returns the vertex count added."""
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


def smooth_sharp(ob, sharp_deg=35):
    me = ob.data
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    try:
        me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    except Exception as exc:  # noqa: BLE001
        print("[loop] sharp edges skipped:", exc)


# ---------------------------------------------------------------------------
# Cutters (boolean difference) and cut-face detection
# ---------------------------------------------------------------------------
class Cut:
    """A boolean cutter plus a test telling whether a polygon lies on one of its boundary planes."""

    def __init__(self, obj, test):
        self.obj = obj
        self.test = test


def prism(name, poly_xy, z0, z1):
    """Convex polygon (CCW) extruded between z0 and z1."""
    bm = bmesh.new()
    bot = [bm.verts.new((x, y, z0)) for x, y in poly_xy]
    top = [bm.verts.new((x, y, z1)) for x, y in poly_xy]
    bm.faces.new(list(reversed(bot)))
    bm.faces.new(top)
    n = len(poly_xy)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    return obj_from_bm(name, bm)


def wedge_cut(name, a0, a1, z0, z1, center=(0.0, 0.0), reach=40.0):
    """Sector between azimuths a0 and a1 (deg, a1 - a0 < 180), around center, between z0 and z1."""
    cx, cy = center
    n = 8
    ring = [(cx, cy)] + [(cx + reach * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                          cy + reach * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    ob = prism(name, ring, z0, z1)

    def test(c, nrm):
        rel = Vector((c.x - cx, c.y - cy, 0))
        in_z = z0 - 1e-3 <= c.z <= z1 + 1e-3
        for a in (a0, a1):
            u, t = radial(a), tangential(a)
            if in_z and abs(rel.dot(t)) < 4e-3 and rel.dot(u) > -1e-3 and abs(nrm.dot(t)) > 0.98:
                return True
        for z in (z0, z1):
            if abs(c.z - z) < 4e-3 and abs(nrm.z) > 0.98 and rel.length > 1e-6:
                ang = angle_deg(rel.x, rel.y)
                if a0 - 0.5 <= ang <= a1 + 0.5:
                    return True
        return False
    return Cut(ob, test)


def halfspace_cut(name, point, normal, z0, z1, center=None, reach=40.0):
    """Vertical half-space {(p - point) . normal > 0} (normal horizontal) between z0 and z1."""
    n = Vector((normal[0], normal[1], 0)).normalized()
    t = Vector((-n.y, n.x, 0))
    p = Vector(point)
    ring = [(p + t * -reach).to_2d(), (p + t * reach).to_2d(),
            (p + t * reach + n * reach).to_2d(), (p + t * -reach + n * reach).to_2d()]
    ob = prism(name, [(v.x, v.y) for v in ring], z0, z1)

    def test(c, nrm):
        return (z0 - 1e-3 <= c.z <= z1 + 1e-3 and abs((c - p).dot(n)) < 4e-3 and abs(nrm.dot(n)) > 0.98)
    return Cut(ob, test)


def tilted_halfspace_cut(name, point, normal, reach=30.0):
    """General half-space {(p - point) . normal > 0}: a big box with one face on the plane."""
    n = Vector(normal).normalized()
    ref = Z_AXIS if abs(n.z) < 0.9 else Vector((1, 0, 0))
    e1 = (ref - n * ref.dot(n)).normalized()
    e2 = n.cross(e1)
    p = Vector(point)
    bm = bmesh.new()
    corners = []
    for sgn_n in (0.0, 1.0):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(bm.verts.new(p + n * (reach * sgn_n) + e1 * (reach * sx) + e2 * (reach * sy)))
    bm.faces.new(list(reversed(corners[:4])))
    bm.faces.new(corners[4:])
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((corners[i], corners[j], corners[4 + j], corners[4 + i]))
    ob = obj_from_bm(name, bm)

    def test(c, nrm):
        return abs((c - p).dot(n)) < 4e-3 and abs(nrm.dot(n)) > 0.98
    return Cut(ob, test)


def apply_bool(ob, cutters, operation="DIFFERENCE", use_self=False):
    """use_self: the operand is made of overlapping closed solids (merged primitives), the exact solver must resolve them."""
    for c in cutters:
        m = ob.modifiers.new("bool", "BOOLEAN")
        m.operation = operation
        m.object = c.obj if isinstance(c, Cut) else c
        m.solver = "EXACT"
        if use_self:
            m.use_self = True
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        ob.modifiers.clear()
        old = ob.data
        ob.data = me
        bpy.data.meshes.remove(old)


def finish_mesh(ob, mats, cuts=(), inner_test=None, bevel=0.012, sharp_deg=35, segments=3):
    """mats = [outer, cut, inner?]; per-face material, smooth shading, bevel on sharp edges."""
    me = ob.data
    me.materials.clear()
    for m in mats:
        me.materials.append(m)
    idx = []
    for p in me.polygons:
        c, n = p.center, p.normal
        if any(ct.test(c, n) for ct in cuts):
            idx.append(1)
        elif inner_test is not None and inner_test(c):
            idx.append(2)
        else:
            idx.append(0)
    me.polygons.foreach_set("material_index", idx)
    smooth_sharp(ob, sharp_deg)
    if bevel > 0:
        b = ob.modifiers.new("bevel", "BEVEL")
        b.width = bevel
        b.segments = segments
        b.limit_method = "ANGLE"
        b.angle_limit = math.radians(sharp_deg)
        b.use_clamp_overlap = True


# ---------------------------------------------------------------------------
# Pipe centerlines and half-pipe sweeps
# ---------------------------------------------------------------------------
def fillet_polyline(points, bend_r, step=0.05):
    """Round the corners of a polyline with arcs, then resample every `step` meters.

    Returns (points, tangents) as lists of Vectors; the last point is the exact end of the polyline.
    """
    pts = [Vector(p) for p in points]
    n = len(pts)
    D = [(pts[i + 1] - pts[i]).normalized() for i in range(n - 1)]
    L = [(pts[i + 1] - pts[i]).length for i in range(n - 1)]
    dense = [pts[0]]
    for i in range(1, n - 1):
        th = math.acos(max(-1.0, min(1.0, D[i - 1].dot(D[i]))))
        if th < 1e-4:
            dense.append(pts[i])
            continue
        lim = min(L[i - 1] * (1.0 if i - 1 == 0 else 0.5), L[i] * (1.0 if i == n - 2 else 0.5)) * 0.999
        tl = min(bend_r * math.tan(th / 2), lim)
        r_eff = tl / math.tan(th / 2)
        p_in = pts[i] - D[i - 1] * tl
        inward = (D[i] - D[i - 1] * D[i].dot(D[i - 1])).normalized()  # perpendicular to the incoming direction
        center = p_in + inward * r_eff
        axis = D[i - 1].cross(D[i]).normalized()
        a0 = p_in - center
        steps = max(8, int(r_eff * th / 0.01))
        for k in range(steps + 1):
            dense.append(center + Matrix.Rotation(th * k / steps, 3, axis) @ a0)
    dense.append(pts[-1])
    # uniform resample
    cum = [0.0]
    for a, b in zip(dense, dense[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = cum[-1]
    m = max(2, int(round(total / step)))
    out = []
    j = 0
    for k in range(m + 1):
        s = total * k / m
        while j < len(cum) - 2 and cum[j + 1] < s:
            j += 1
        seg = max(cum[j + 1] - cum[j], 1e-12)
        out.append(dense[j].lerp(dense[j + 1], (s - cum[j]) / seg))
    tang = []
    for i in range(len(out)):
        a = out[max(i - 1, 0)]
        b = out[min(i + 1, len(out) - 1)]
        tang.append((b - a).normalized())
    return out, tang


def resample_uniform(pts, step=0.05):
    pts = [Vector(p) for p in pts]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + (b - a).length)
    total = cum[-1]
    m = max(2, int(round(total / step)))
    out = []
    j = 0
    for k in range(m + 1):
        s = total * k / m
        while j < len(cum) - 2 and cum[j + 1] < s:
            j += 1
        seg = max(cum[j + 1] - cum[j], 1e-12)
        out.append(pts[j].lerp(pts[j + 1], (s - cum[j]) / seg))
    return out


def catmull(points, n_per=20):
    """Centripetal Catmull-Rom through points (list of Vectors)."""
    Pp = [points[0] * 2 - points[1]] + list(points) + [points[-1] * 2 - points[-2]]
    op = []
    for i in range(1, len(Pp) - 2):
        p0, p1, p2, p3 = Pp[i - 1], Pp[i], Pp[i + 1], Pp[i + 2]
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
    op.append(Pp[-2].copy())
    return op


def hermite(p0, t0, p1, t1, n=24):
    """Cubic Hermite curve from p0 (tangent t0) to p1 (tangent t1), n + 1 points."""
    out = []
    for i in range(n + 1):
        s = i / n
        h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
        h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        out.append(p0 * h00 + t0 * h10 + p1 * h01 + t1 * h11)
    return out


def cut_frames(tang, face_h):
    """Per sample unit vector u (pointing to the removed half), perpendicular to the tangent.

    Horizontal runs are cut by a horizontal plane (u = +z, the top half is removed, seen from above).
    Vertical runs are cut by a vertical plane facing the camera (u = face_h). The two rules are blended.
    """
    out = []
    h = Vector((face_h.x, face_h.y, 0)).normalized()
    for t in tang:
        u1 = Z_AXIS - t * Z_AXIS.dot(t)
        u2 = h - t * h.dot(t)
        w = smoothstep(0.80, 0.95, abs(t.z))
        if u1.length < 1e-6:
            w = 1.0
        u1 = u1.normalized() if u1.length > 1e-6 else u2.normalized()
        u2 = u2.normalized()
        u = (u1 * (1 - w) + u2 * w)
        u = (u - t * u.dot(t)).normalized()
        out.append(u)
    return out


def half_pipe(name, pts, tang, frames_u, r_in, r_out, side=40, caps=True):
    """Half pipe (the half opposite to u is kept). Materials: 0 outer, 1 cut faces, 2 inner."""
    bm = bmesh.new()
    rings = []
    for p, t, u in zip(pts, tang, frames_u):
        v = t.cross(u)
        ring = []
        for k in range(side + 1):  # outer arc, phi from 90 to 270 deg measured from u
            phi = math.pi / 2 + math.pi * k / side
            ring.append(bm.verts.new(p + (u * math.cos(phi) + v * math.sin(phi)) * r_out))
        for k in range(side + 1):  # inner arc back, phi from 270 to 90 deg
            phi = 3 * math.pi / 2 - math.pi * k / side
            ring.append(bm.verts.new(p + (u * math.cos(phi) + v * math.sin(phi)) * r_in))
        rings.append(ring)
    nr = 2 * (side + 1)
    mats = []
    faces = []
    for i in range(len(rings) - 1):
        A, B = rings[i], rings[i + 1]
        for k in range(nr):
            k2 = (k + 1) % nr
            f = bm.faces.new((A[k], A[k2], B[k2], B[k]))
            if k < side:
                mats.append(0)
            elif k == side:
                mats.append(1)
            elif k < 2 * side + 1:
                mats.append(2)
            else:
                mats.append(1)
            faces.append(f)
    if caps:
        for ring in (rings[0], list(reversed(rings[-1]))):
            f = bm.faces.new(ring)
            mats.append(1)
            faces.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("material_index", mats)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def principled(name, hexc, metallic=0.0, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*hex_lin(hexc), 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


def fuel_material(pal, z_lo, z_hi, z_first, pitch, band):
    """Zircaloy assemblies with lighter spacer-grid bands every `pitch` meters."""
    m = principled("zirc", pal["zircaloy"], 0.85, 0.38)
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bsdf = N["Principled BSDF"]
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs[0])
    sub = N.new("ShaderNodeMath"); sub.operation = "SUBTRACT"; sub.inputs[1].default_value = z_first
    L.new(sep.outputs["Z"], sub.inputs[0])
    div = N.new("ShaderNodeMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = pitch
    L.new(sub.outputs[0], div.inputs[0])
    fr = N.new("ShaderNodeMath"); fr.operation = "FRACT"
    L.new(div.outputs[0], fr.inputs[0])
    lt = N.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = band
    L.new(fr.outputs[0], lt.inputs[0])
    lo = N.new("ShaderNodeMath"); lo.operation = "GREATER_THAN"; lo.inputs[1].default_value = z_lo
    L.new(sep.outputs["Z"], lo.inputs[0])
    hi = N.new("ShaderNodeMath"); hi.operation = "LESS_THAN"; hi.inputs[1].default_value = z_hi
    L.new(sep.outputs["Z"], hi.inputs[0])
    m1 = N.new("ShaderNodeMath"); m1.operation = "MULTIPLY"
    L.new(lt.outputs[0], m1.inputs[0]); L.new(lo.outputs[0], m1.inputs[1])
    m2 = N.new("ShaderNodeMath"); m2.operation = "MULTIPLY"
    L.new(m1.outputs[0], m2.inputs[0]); L.new(hi.outputs[0], m2.inputs[1])
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*hex_lin(pal["zircaloy"]), 1)
    mix.inputs["B"].default_value = (*hex_lin(pal["spacer_grid"]), 1)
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


def cherenkov_material(pal, strength, z0, z1):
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
    mr.inputs["From Min"].default_value = z0
    mr.inputs["From Max"].default_value = z1
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = math.pi
    L.new(sep.outputs["Z"], mr.inputs["Value"])
    sn = N.new("ShaderNodeMath"); sn.operation = "SINE"
    L.new(mr.outputs["Result"], sn.inputs[0])
    mul = N.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = strength
    L.new(sn.outputs[0], mul.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*hex_lin(pal["cherenkov"]), 1)
    L.new(mul.outputs[0], em.inputs["Strength"])
    L.new(em.outputs[0], out.inputs["Volume"])
    return m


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


def light_rig(target, cam_az_deg, scale, cam_loc=None, gain=1.0):
    """The color test rig (key softbox, two vertical rim strips, fill), rotated to the camera azimuth.

    Positions scale with `scale` (size and power scale so the irradiance stays the same).
    """
    base_az = -112.0
    rot = Matrix.Rotation(math.radians(cam_az_deg - base_az), 3, "Z")
    t0 = Vector((0, 0, 7.7))
    tgt = Vector(target)

    def place(v):
        return tgt + (rot @ (Vector(v) - t0)) * scale

    def aim(v):
        return tgt + (rot @ (Vector(v) - t0)) * scale

    s2 = scale * scale * gain
    area_light("key", place((-12, -14, 20)), aim((0, 0, 7)), 10 * scale, 4200 * s2, (1.0, 0.93, 0.84), 4 * scale)
    area_light("rim_l", place((-13, 7, 9)), aim((0, 0, 8)), 1.6 * scale, 5200 * s2, (0.75, 0.84, 1.0), 15 * scale)
    area_light("rim_r", place((13, 6, 10)), aim((0, 0, 8)), 1.6 * scale, 5200 * s2, (1.0, 0.95, 0.9), 15 * scale)
    area_light("fill", place((9, -16, 4)), aim((0, 0, 6)), 8 * scale, 700 * s2, (0.95, 0.96, 1.0), 5 * scale)
    if cam_loc is not None:  # soft fill from the camera side, so the cut interiors are readable
        area_light("fill_cam", Vector(cam_loc) * 0.5 + tgt * 0.5, tgt, 6 * scale, 450 * s2, (0.9, 0.94, 1.0), 6 * scale)


def setup_render(sc, pal, preview, res, samples):
    sc.render.engine = "CYCLES"
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        cp.compute_device_type = "OPTIX"
        cp.refresh_devices()
        for d in cp.devices:
            d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"
    except Exception as exc:  # noqa: BLE001
        print("[loop] GPU setup failed:", exc)
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.01 if preview else 0.005
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.denoising_use_gpu = True
    except Exception:
        pass
    sc.cycles.max_bounces = 8
    sc.cycles.transparent_max_bounces = 32
    sc.cycles.volume_bounces = 0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 50 if preview else 100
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
    bg_cam.inputs["Color"].default_value = (*hex_lin(pal["background"]), 1)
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
                print("[loop] glare input", k, exc)
        ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
        ng.links.new(gl.outputs["Image"], out.inputs[0])
        sc.render.use_compositing = True
    except Exception as exc:  # noqa: BLE001
        print("[loop] compositor bloom skipped:", exc)
