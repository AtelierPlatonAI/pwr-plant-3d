"""Film v2 visual elements (Blender side): H2O molecule, crowd, halo, heat waves, circuit loops, 1D moments, CFD mesh and field.

Everything here is driven per frame from Python (functions take the time and the camera, rebuild meshes with numpy and foreach_set), so a
frame never depends on the previous one. Code and comments in English.

Conventions
- `cam` is a mathutils Vector (camera location), `tv` = (sensor height / 2) / lens, `wpp(pos)` world meters per frame pixel at `pos`
  for a frame of 2700 px.
- Heat = ribbons (thin glowing arcs, no spheres). Water = H2O ball-and-stick. They never share a material.
"""
import math
import os

import bpy
import numpy as np
from mathutils import Vector

import common as C
import lib3d as L3

SENSOR_H = 36.0
FRAME_H = 2700.0
HEAT = "#FFD08A"                 # palette plant.heat_relay
O_COLOR = "#D9534A"              # CPK red, slightly desaturated for the film palette
H_COLOR = "#FFF1E2"              # warm white
BOND_COLOR = "#C9CED6"
BOND_ANGLE = 104.5               # H-O-H, degrees
BOND_LEN = 1.95                  # O-H distance in oxygen radii (spheres 1.0 and 0.6: a short visible stick of 0.35)
H_RADIUS = 0.6
STICK_R = 0.16
CROWD_SCALE, CROWD_LUM = 0.8, 0.35


def smoothstep(x):
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lin(hexc):
    return np.array(L3.hex_lin(hexc), dtype=np.float32)


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------
def set_mesh(ob, verts, tris, attrs=None, smooth=True):
    """Replace the geometry of ob with triangles. attrs: name -> (array, 'FLOAT_COLOR'|'FLOAT') per point (len(verts) rows)."""
    me = ob.data
    me.clear_geometry()
    n, m = len(verts), len(tris)
    if n == 0 or m == 0:
        return
    me.vertices.add(n)
    me.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).ravel())
    me.loops.add(m * 3)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(tris, dtype=np.int32).ravel())
    me.polygons.add(m)
    me.polygons.foreach_set("loop_start", np.arange(m, dtype=np.int32) * 3)
    me.polygons.foreach_set("use_smooth", np.full(m, bool(smooth)))
    me.update()
    for name in list(me.attributes.keys()):
        if name in (attrs or {}) or name.startswith("fx_"):
            me.attributes.remove(me.attributes[name])
    for name, (arr, typ) in (attrs or {}).items():
        a = me.attributes.new(name, typ, "POINT")
        a.data.foreach_set("color" if typ == "FLOAT_COLOR" else "value", np.ascontiguousarray(arr, dtype=np.float32).ravel())


def new_object(name, col, mat=None, shadow=False):
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    ob.visible_shadow = shadow
    return ob


def fx_collection(name="plant_fx"):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def clear_collection(col):
    for ob in list(col.objects):
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)


_UNIT = {}


def unit_sphere(subdiv):
    if subdiv not in _UNIT:
        import bmesh
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        v = np.array([tuple(x.co) for x in bm.verts], dtype=np.float32)
        f = np.array([[x.index for x in fc.verts] for fc in bm.faces], dtype=np.int32)
        bm.free()
        _UNIT[subdiv] = (v, f)
    return _UNIT[subdiv]


def unit_cylinder(sides):
    """Open cylinder along +z, radius 1, from 0 to 1."""
    a = np.arange(sides) * 2 * np.pi / sides
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    v = np.concatenate([np.c_[ring, np.zeros(sides)], np.c_[ring, np.ones(sides)]]).astype(np.float32)
    f = []
    for i in range(sides):
        j = (i + 1) % sides
        f += [[i, j, sides + j], [i, sides + j, sides + i]]
    return v, np.array(f, dtype=np.int32)


def rot_between(a, b):
    """Rotation matrix taking unit vector a onto unit vector b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -0.999999:
        o = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        o /= np.linalg.norm(o)
        return 2 * np.outer(o, o) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def rodrigues(axes, angles):
    """Batch rotation matrices (K,3,3) from unit axes (K,3) and angles (K,)."""
    k = axes
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    kx = np.zeros((len(k), 3, 3))
    kx[:, 0, 1], kx[:, 0, 2] = -k[:, 2], k[:, 1]
    kx[:, 1, 0], kx[:, 1, 2] = k[:, 2], -k[:, 0]
    kx[:, 2, 0], kx[:, 2, 1] = -k[:, 1], k[:, 0]
    kk = k[:, :, None] * k[:, None, :]
    return c * np.eye(3)[None] + s * kx + (1 - c) * kk


def random_axes(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# H2O ball and stick
# ---------------------------------------------------------------------------
_H2O = {}


def h2o_template(subdiv=2, sides=10):
    """One molecule in oxygen-radius units, centred on the centroid of its three atoms: verts, tris, part id (0 O, 1 H, 2 bond)."""
    key = (subdiv, sides)
    if key in _H2O:
        return _H2O[key]
    half = math.radians(BOND_ANGLE / 2.0)
    hpos = [np.array([math.sin(half) * BOND_LEN * s, math.cos(half) * BOND_LEN, 0.0]) for s in (1, -1)]
    sv, sf = unit_sphere(subdiv)
    cv, cf = unit_cylinder(sides)
    V, F, P = [], [], []
    off = 0

    def add(v, f, part):
        nonlocal off
        V.append(v)
        F.append(f + off)
        P.append(np.full(len(v), part, dtype=np.int32))
        off += len(v)

    add(sv, sf, 0)
    for h in hpos:
        add(sv * H_RADIUS + h, sf, 1)
        d = h / np.linalg.norm(h)
        R = rot_between([0, 0, 1], d)
        add((cv * [STICK_R, STICK_R, np.linalg.norm(h) * 0.98]) @ R.T, cf, 2)
    V, F, P = np.concatenate(V), np.concatenate(F), np.concatenate(P)
    centre = (np.zeros(3) + hpos[0] + hpos[1]) / 3.0
    V = V - centre.astype(np.float32)
    _H2O[key] = (V.astype(np.float32), F, P)
    return _H2O[key]


def part_colors(P, lum=1.0):
    pal = np.stack([lin(O_COLOR), lin(H_COLOR), lin(BOND_COLOR)])
    return pal[P] * lum


def molecule_mesh(positions, radius, rot, lum=1.0, subdiv=2, sides=10, tint=None):
    """Batch of K molecules. positions (K,3), radius (K,) oxygen radius in m, rot (K,3,3). Returns verts, tris, color (N,4)."""
    tv, tf, tp = h2o_template(subdiv, sides)
    K, n = len(positions), len(tv)
    V = np.einsum("vj,kij->kvi", tv, rot) * np.asarray(radius)[:, None, None] + np.asarray(positions)[:, None, :]
    F = tf[None] + (np.arange(K) * n)[:, None, None]
    col = part_colors(tp, lum)
    if tint is not None:
        col = col * tint
    col4 = np.concatenate([np.broadcast_to(col, (K, n, 3)), np.ones((K, n, 1))], axis=2)
    return V.reshape(-1, 3), F.reshape(-1, 3), col4.reshape(-1, 4)


def molecule_material(name, emit=0.9, rough=0.32):
    """Principled + emission, both from the vertex color attribute 'col' (per atom)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "col"
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Specular IOR Level"].default_value = 0.6
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = emit
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(at.outputs["Color"], bs.inputs["Base Color"])
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(bs.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    return m


def emission_attr_material(name, strength=1.0):
    """Opaque pure emission of the vertex color 'col' (no lighting: the color is exactly the data color)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "col"
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def glow_material(name, strength=4.0, blended=True):
    """Soft glowing sprite or ribbon: emission of the vertex color 'col' times the vertex value 'a' as opacity, nothing else.
    Used by halos, heat waves, rings, loops. Opacity 0 means fully absent (no residue)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ac = nt.nodes.new("ShaderNodeAttribute")
    ac.attribute_name = "col"
    aa = nt.nodes.new("ShaderNodeAttribute")
    aa.attribute_name = "a"
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ac.outputs["Color"], em.inputs["Color"])
    nt.links.new(aa.outputs["Fac"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "BLENDED" if blended else "DITHERED"
    m.use_backface_culling = False
    return m


# ---------------------------------------------------------------------------
# Camera-facing primitives
# ---------------------------------------------------------------------------
def view_basis(cam, p):
    """Right and up vectors of a sprite at p facing the camera (world up as reference)."""
    f = (np.asarray(p, float) - np.asarray(cam, float))
    f /= max(np.linalg.norm(f), 1e-12)
    r = np.cross(f, [0, 0, 1.0])
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1.0, 0, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


def disc_mesh(center, cam, radius, color, alpha_center=1.0, rings=6, segs=48, inner=0.0, falloff=2.0, lift=0.0):
    """Camera-facing disc (or annulus when inner > 0) with a radial falloff of the opacity, as numpy arrays. For halos and rings."""
    c = np.asarray(center, float)
    r, u, f = view_basis(cam, c)
    c = c - f * lift
    ang = np.arange(segs) * 2 * np.pi / segs
    rad = np.linspace(inner, 1.0, rings + 1)
    V, A = [], []
    for k, q in enumerate(rad):
        V.append(c + radius * q * (np.cos(ang)[:, None] * r + np.sin(ang)[:, None] * u))
        A.append(np.full(segs, alpha_center * (1.0 - q) ** falloff if inner == 0.0 else alpha_center))
    V = np.concatenate(V)
    F = []
    for k in range(rings):
        for i in range(segs):
            j = (i + 1) % segs
            a0, a1 = k * segs, (k + 1) * segs
            F += [[a0 + i, a0 + j, a1 + j], [a0 + i, a1 + j, a1 + i]]
    col = np.tile(np.asarray(color, np.float32).reshape(1, 3), (len(V), 1))
    col = np.c_[col, np.ones(len(V))]
    return V, np.array(F, np.int32), col, np.concatenate(A)


def ring_mesh(center, cam, radius, width, color, alpha=1.0, segs=64, lift=0.0):
    """Thin camera-facing ring (annulus with soft edges) of constant world width."""
    c = np.asarray(center, float)
    r, u, f = view_basis(cam, c)
    c = c - f * lift
    ang = np.arange(segs) * 2 * np.pi / segs
    radii = [radius - width, radius, radius + width]
    al = [0.0, alpha, 0.0]
    V, A = [], []
    for q, a in zip(radii, al):
        V.append(c + q * (np.cos(ang)[:, None] * r + np.sin(ang)[:, None] * u))
        A.append(np.full(segs, a))
    V = np.concatenate(V)
    F = []
    for k in range(2):
        for i in range(segs):
            j = (i + 1) % segs
            a0, a1 = k * segs, (k + 1) * segs
            F += [[a0 + i, a0 + j, a1 + j], [a0 + i, a1 + j, a1 + i]]
    col = np.c_[np.tile(np.asarray(color, np.float32).reshape(1, 3), (len(V), 1)), np.ones(len(V))]
    return V, np.array(F, np.int32), col, np.concatenate(A)


def ribbons(polylines, widths, alphas, color, cam, lift=0.0):
    """Thin ribbons along polylines, always facing the camera, with a soft cross profile (edge 0, centre 1, edge 0).

    polylines: list of (n_i, 3) arrays, widths: list of float or (n_i,) arrays (world full width), alphas: list of (n_i,) arrays.
    Returns verts, tris, color (N,4), alpha (N,). Colors may be one rgb or a list per polyline."""
    V, F, A, Cc = [], [], [], []
    off = 0
    cam = np.asarray(cam, float)
    for i, (pl, w, al) in enumerate(zip(polylines, widths, alphas)):
        pl = np.asarray(pl, float)
        n = len(pl)
        if n < 2:
            continue
        w = np.broadcast_to(np.asarray(w, float), (n,))
        al = np.broadcast_to(np.asarray(al, float), (n,))
        tg = np.gradient(pl, axis=0)
        tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
        vd = pl - cam
        vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-12)
        side = np.cross(tg, vd)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        ctr = pl - vd * lift
        V += [ctr - side * w[:, None] * 0.5, ctr, ctr + side * w[:, None] * 0.5]
        A += [np.zeros(n), al, np.zeros(n)]
        col = color[i] if isinstance(color, list) else color
        Cc += [np.tile(np.asarray(col, np.float32).reshape(1, 3), (n, 1))] * 3
        for k in range(n - 1):
            for s in range(2):
                a0, a1 = off + s * n + k, off + (s + 1) * n + k
                F += [[a0, a0 + 1, a1 + 1], [a0, a1 + 1, a1]]
        off += 3 * n
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros((0, 4)), np.zeros(0)
    V = np.concatenate(V)
    Cc = np.concatenate(Cc)
    return V, np.array(F, np.int32), np.c_[Cc, np.ones(len(Cc))], np.concatenate(A)


def tube_mesh(points, radius, sides=8, color=None, alpha=None):
    """Tube along a polyline (numpy), parallel transport frame. radius scalar or per point. Returns verts, tris, color, alpha."""
    P = np.asarray(points, float)
    n = len(P)
    rad = np.broadcast_to(np.asarray(radius, float), (n,))
    tg = np.gradient(P, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    ref = np.array([0, 0, 1.0])
    nrm = np.cross(tg[0], ref)
    if np.linalg.norm(nrm) < 1e-6:
        nrm = np.cross(tg[0], [1.0, 0, 0])
    nrm /= np.linalg.norm(nrm)
    ang = np.arange(sides) * 2 * np.pi / sides
    V = np.zeros((n, sides, 3))
    for i in range(n):
        nrm = nrm - tg[i] * (nrm @ tg[i])
        nl = np.linalg.norm(nrm)
        nrm = nrm / nl if nl > 1e-9 else np.cross(tg[i], [1.0, 0, 0]) / max(np.linalg.norm(np.cross(tg[i], [1.0, 0, 0])), 1e-9)
        bi = np.cross(tg[i], nrm)
        V[i] = P[i] + rad[i] * (np.cos(ang)[:, None] * nrm + np.sin(ang)[:, None] * bi)
    F = []
    for i in range(n - 1):
        for j in range(sides):
            j2 = (j + 1) % sides
            a, b = i * sides + j, i * sides + j2
            F += [[a, b, b + sides], [a, b + sides, a + sides]]
    col = np.tile(np.asarray(color if color is not None else [1, 1, 1], np.float32).reshape(1, 3), (n * sides, 1))
    al = np.ones(n * sides) if alpha is None else np.repeat(np.broadcast_to(np.asarray(alpha, float), (n,)), sides)
    return V.reshape(-1, 3), np.array(F, np.int32), np.c_[col, np.ones(n * sides)], al


class Layer:
    """One mesh object with a glow material that is refilled every frame (halos, waves, rings, loops, lines)."""

    def __init__(self, name, strength=4.0, col=None, blended=True):
        self.col = col or fx_collection()
        self.mat = glow_material(name + "_mat", strength, blended)
        self.ob = new_object(name, self.col, self.mat)

    def fill(self, V, F, C4, A, smooth=True):
        if len(V) == 0:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        set_mesh(self.ob, V, F, {"col": (C4, "FLOAT_COLOR"), "a": (A, "FLOAT")}, smooth)

    def hide(self):
        self.ob.hide_render = True


def merge(parts):
    """Concatenate several (V, F, C4, A) tuples."""
    parts = [p for p in parts if p is not None and len(p[0])]
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros((0, 4)), np.zeros(0)
    V, F, Cc, A = [], [], [], []
    off = 0
    for v, f, c, a in parts:
        V.append(v)
        F.append(f + off)
        Cc.append(c)
        A.append(a)
        off += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(Cc), np.concatenate(A)


def wpp(pos, cam, lens):
    """World meters per frame pixel (2700 px high frame) at pos."""
    d = float(np.linalg.norm(np.asarray(pos, float) - np.asarray(cam, float)))
    return d * (SENSOR_H / 2.0 / lens) / (FRAME_H / 2.0)


# ---------------------------------------------------------------------------
# Hero molecule: ball and stick + halo + optional ring (+ trail, handled by animate.track_trail)
# ---------------------------------------------------------------------------
def smooth_lift(fr, segs, passes=2):
    """Smooth the per-vertex lift fractions of a camera-facing disc or ring (blocks of `segs` vertices, one block per radius): grow every lifted
    sector by one vertex on each side, then average over three vertices, so that the lifted surface follows the geometry it must clear."""
    fr = np.asarray(fr, float).reshape(-1, segs)
    for _ in range(passes):
        fr = np.maximum(fr, np.maximum(np.roll(fr, 1, axis=1), np.roll(fr, -1, axis=1)))      # the grown value of every neighbour is >= the value of the vertex itself
        fr = (np.roll(fr, 1, axis=1) + fr + np.roll(fr, -1, axis=1)) / 3.0                       # so the average never drops below the lift a vertex needs
    return fr.reshape(-1)


def lift_along_rays(V, cam, fr):
    """Move every vertex toward the camera along its own camera ray by the fraction `fr` of its distance. The projection on screen does not change
    (the shape stays a round ring or disc) and the world size shrinks with the distance, so the screen width stays the same."""
    cam = np.asarray(cam, float)
    return cam + (np.asarray(V, float) - cam) * (1.0 - np.asarray(fr, float))[:, None]


def clear_fraction(V, cam, hit, margin=0.03):
    """Lift fraction (0 = nothing in front) that puts each vertex of V just in front of the first surface seen from the camera (`hit`: distances)."""
    D = np.linalg.norm(np.asarray(V, float) - np.asarray(cam, float), axis=1)
    return np.where(hit < D * 0.998, np.clip(1.0 - hit * (1.0 - margin) / D, 0.0, 0.95), 0.0)


class Hero:
    probe = None             # set by animate.py for the clearance pass: probe(cam, points) -> distance from the camera to the first surface of the scene along each ray
    frame_lift = {}          # per hero tag of the frame: dict(halo=[...], ring=[...]) lift fractions computed by the clearance pass (plan record "hl")

    def __init__(self, tag="m1", face=True, wob0=0.3, roll0=0.15):
        self.tag = tag
        self.need = None
        self.face, self.wob0, self.roll0 = face, wob0, roll0
        col = fx_collection()
        self.mat = molecule_material(f"h2o_hero_{tag}", emit=1.1, rough=0.28)
        self.body = new_object(f"h2o_hero_{tag}", col, self.mat)
        self.halo = Layer(f"halo_{tag}", strength=2.2, col=col)
        self.ring = Layer(f"ring_{tag}", strength=3.0, col=col)
        self.rng = np.random.default_rng(11 + hash(tag) % 97)
        self.q0 = rodrigues(random_axes(self.rng, 1), self.rng.uniform(0, 6.28, 1))[0]
        self.axis = random_axes(self.rng, 1)[0]

    def update(self, pos, radius, temp_c, cam, t=0.0, ring=0.0, halo=1.0, lift=0.0, halo_scale=3.0, turn_rate=0.7, ring_lift=0.6, ring_scale=4.0, ring_w=None):
        """pos: centre, radius: oxygen radius (m). ring 0..1 opacity of the highlight ring, halo 0..1 strength of the halo."""
        cam = np.asarray(cam, float)
        pos = np.asarray(pos, float)
        d = pos - cam
        d /= np.linalg.norm(d)
        p = pos - d * lift
        if self.face:
            # molecule plane faces the camera (both hydrogens visible), bisector up on screen, slow wobble about the vertical axis
            r_, u_, f_ = view_basis(cam, pos)
            Rv = np.stack([r_, u_, -f_], axis=1)
            wob = 0.55 * math.sin(turn_rate * t) + self.wob0
            roll = 0.25 * math.sin(turn_rate * 0.7 * t + 1.0) + self.roll0
            Ry = np.array([[math.cos(wob), 0, math.sin(wob)], [0, 1, 0], [-math.sin(wob), 0, math.cos(wob)]])
            Rz = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
            R = Rv @ Rz @ Ry
        else:
            R = rodrigues(self.axis[None], np.array([turn_rate * t]))[0] @ self.q0
        V, F, Cc = molecule_mesh(p[None], np.array([radius]), R[None], 1.0, subdiv=3, sides=14)
        set_mesh(self.body, V, F, {"col": (Cc, "FLOAT_COLOR")})
        self.body.hide_render = False
        tcol = np.array(C.temp_color_lin(temp_c), np.float32)
        tbl = Hero.frame_lift.get(self.tag, {})
        self.need = {}
        if halo > 0.004:
            V, F, Cc, A = disc_mesh(p + d * radius * 0.8, cam, radius * halo_scale, tcol, alpha_center=0.85 * halo, falloff=2.2, rings=8)
            if "halo" in tbl:
                V = lift_along_rays(V, cam, tbl["halo"])
            if Hero.probe is not None:                       # clearance pass: how far must each vertex of the visible part of the halo come forward
                vis = A > 0.03 * halo
                fr = np.zeros(len(V))
                fr[vis] = clear_fraction(V[vis], cam, Hero.probe(cam, V[vis]))
                self.need["halo"] = smooth_lift(fr, 48)
            self.halo.fill(V, F, Cc, A)
        else:
            self.halo.hide()
        if ring > 0.004:
            V, F, Cc, A = ring_mesh(p - d * radius * ring_lift, cam, radius * ring_scale, ring_w if ring_w else radius * 0.12, lin(H_COLOR), alpha=ring)
            if "ring" in tbl:
                V = lift_along_rays(V, cam, np.tile(tbl["ring"], 3))
            if Hero.probe is not None:
                fr = clear_fraction(V, cam, Hero.probe(cam, V))
                self.need["ring"] = smooth_lift(fr.reshape(3, 64).max(axis=0), 64, passes=3)          # one value per angle, shared by the three radii of the ring
            self.ring.fill(V, F, Cc, A)
        else:
            self.ring.hide()

    def hide(self):
        self.body.hide_render = True
        self.halo.hide()
        self.ring.hide()


# ---------------------------------------------------------------------------
# Crowd
# ---------------------------------------------------------------------------
class Crowd:
    """Dimmer molecules that flow along `flow` (unit vector) at `speed` m per unit time, inside a region given by a box and an accept
    function. Positions wrap along the flow axis inside [s0, s1] so the crowd is the same whatever the time."""

    def __init__(self, tag, box_lo, box_hi, n, accept=None, flow=(0, 0, 1), seed=5, jitter=0.0, min_dist=0.0):
        """min_dist: dart throwing spacing (blue noise, no clumps), 0 for plain random."""
        self.rng = np.random.default_rng(seed)
        lo, hi = np.asarray(box_lo, float), np.asarray(box_hi, float)
        pts = []
        tries = 0
        while sum(len(p) for p in pts) < n * (6 if min_dist else 1) and tries < 80:
            q = lo + (hi - lo) * self.rng.random((max(n, 1000) * 2, 3))
            if accept is not None:
                q = q[accept(q)]
            pts.append(q)
            tries += 1
        cand = np.concatenate(pts) if pts else np.zeros((0, 3))
        if min_dist and len(cand):
            keep, grid = [], {}
            cs = min_dist
            for i, q in enumerate(cand):
                c = tuple((q // cs).astype(int))
                ok = True
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            for j in grid.get((c[0] + dx, c[1] + dy, c[2] + dz), ()):
                                if np.sum((cand[j] - q) ** 2) < min_dist ** 2:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if ok:
                    grid.setdefault(c, []).append(i)
                    keep.append(i)
                    if len(keep) >= n:
                        break
            cand = cand[keep]
        self.P0 = cand[:n]
        self.n = len(self.P0)
        self.flow = np.asarray(flow, float) / np.linalg.norm(flow)
        self.lo, self.hi = lo, hi
        self.axes = random_axes(self.rng, self.n)
        self.ang0 = self.rng.uniform(0, 2 * np.pi, self.n)
        self.spin = self.rng.uniform(0.4, 1.4, self.n)
        self.size = self.rng.uniform(0.85, 1.1, self.n)
        self.phase = self.rng.random(self.n)
        self.ob = new_object(f"crowd_{tag}", fx_collection(), molecule_material(f"h2o_crowd_{tag}", emit=0.2, rough=0.55))
        self.jitter = jitter

    def positions(self, t, speed):
        ax = int(np.argmax(np.abs(self.flow)))
        span = self.hi[ax] - self.lo[ax]
        s = (self.P0[:, ax] - self.lo[ax] + self.flow[ax] * speed * t) % span
        P = self.P0.copy()
        P[:, ax] = self.lo[ax] + s
        return P

    def update(self, t, speed, radius, cam=None, lum=CROWD_LUM, dim=None, fade=1.0, subdiv=2, sides=8, visible=None):
        """radius: oxygen radius of the hero (the crowd is CROWD_SCALE times smaller). visible: optional bool mask."""
        P = self.positions(t, speed)
        idx = np.arange(self.n) if visible is None else np.nonzero(visible)[0]
        if len(idx) == 0 or fade <= 0.004:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        R = rodrigues(self.axes[idx], self.ang0[idx] + self.spin[idx] * t * 0.9)
        V, F, Cc = molecule_mesh(P[idx], radius * CROWD_SCALE * self.size[idx] * fade, R, lum, subdiv=subdiv, sides=sides)
        set_mesh(self.ob, V, F, {"col": (Cc, "FLOAT_COLOR")})


def clear_line_of_sight(P, cam, target, radius):
    """Boolean mask of the points that do NOT hide `target` from the camera (nothing may pass in front of the hero)."""
    cam, target = np.asarray(cam, float), np.asarray(target, float)
    v = target - cam
    L = np.linalg.norm(v)
    u = v / L
    w = P - cam
    t = w @ u
    perp = np.linalg.norm(w - t[:, None] * u, axis=1)
    return ~((t < L + radius * 1.2) & (perp < radius))


class Trail:
    """Short comet trail behind the hero: a soft ribbon, tapered, colored by the temperature at the head, opacity going to 0 at the tail."""

    def __init__(self, tag="m1", strength=2.4):
        self.layer = Layer(f"trail_{tag}", strength=strength)

    def update(self, pts, temps, radius, cam, alpha=1.0):
        """pts (n,3) from the head to the tail, temps (n,) degC (the head temperature colors the whole ribbon). radius: hero oxygen radius."""
        n = len(pts)
        if n < 2 or alpha <= 0.004:
            self.layer.hide()
            return
        k = np.linspace(0, 1, n)
        width = radius * 2.6 * (1 - k) ** 0.9 + 1e-7
        al = alpha * 0.8 * (1 - k) ** 1.4
        col = np.array(C.temp_color_lin(float(temps[0])), np.float32)
        self.layer.fill(*ribbons([np.asarray(pts, float)], [width], [al], col, cam))


# ---------------------------------------------------------------------------
# Circuit loops (wide transition shots): colored tubes that follow the real pipes
# ---------------------------------------------------------------------------
CIRCUIT_COLORS = {"primary": "#F08A4B", "secondary": "#E9C46A", "cooling": "#5BC0C8"}
CIRCUIT_NAMES = {"primary": "Primary circuit", "secondary": "Secondary circuit", "cooling": "Cooling circuit"}


def _seg(d, name):
    return np.array(d["segments"][name], float)


def _join(parts):
    out = [np.asarray(parts[0], float)]
    for p in parts[1:]:
        p = np.asarray(p, float)
        if np.linalg.norm(p[0] - out[-1][-1]) > 1e-6:
            out.append(np.asarray([(out[-1][-1] + p[0]) / 2]))
        out.append(p)
    return np.concatenate(out)


def resample(P, step):
    P = np.asarray(P, float)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    t = np.arange(0.0, s[-1], step)
    t = np.append(t, s[-1])
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], axis=1)


def smooth_path(P, window):
    """Moving average along the polyline (keeps the ends), rounds the corners where two sources are joined."""
    P = np.asarray(P, float)
    if window < 2:
        return P
    k = np.ones(window) / window
    pad = np.concatenate([np.repeat(P[:1], window, 0), P, np.repeat(P[-1:], window, 0)])
    out = np.stack([np.convolve(pad[:, i], k, mode="same") for i in range(3)], axis=1)[window:-window]
    out[0], out[-1] = P[0], P[-1]
    return out


def circuit_paths(root, tracks):
    """Closed loops (n, 3) of the three circuits in plant coordinates, from the molecule tracks and the path files."""
    import json
    nuc = json.load(open(os.path.join(root, "out", "paths_nuclear.json")))
    tur = json.load(open(os.path.join(root, "out", "paths_turbine.json")))
    sit = json.load(open(os.path.join(root, "out", "paths_site.json")))
    lp = json.load(open(os.path.join(root, "data", "primary", "loop_paths.json")))
    m1, m2 = tracks["m1"], tracks["m2"]
    # primary: core inlet -> hot leg -> up the U-tube (m1), down the U-tube, outlet plenum, crossover, pump, cold leg, vessel
    tubes = _seg(lp, "sg_tubes")
    ih = int(np.argmin(np.linalg.norm(tubes - m1.xyz[-1], axis=1)))
    cold_end = _seg(lp, "cold_leg")[-1]
    prim = _join([m1.xyz, tubes[ih:], _seg(lp, "sg_outlet_plenum"), _seg(lp, "crossover_leg"), _seg(lp, "pump"), _seg(lp, "cold_leg"),
                  np.array([cold_end + [-0.2, 0.15, -0.3], [1.6, -1.1, -2.2], [0.9, -0.6, -4.2], m1.xyz[0]])])
    sec = _join([m2.xyz, _seg(tur, "hotwell"), _seg(tur, "condensate_line"), _seg(tur, "feedwater_pumps"), _seg(tur, "hp_heaters"),
                 _seg(tur, "feedwater_line"), _seg(nuc, "sg_feedwater"), _seg(nuc, "sg_downcomer")])
    cool = _join([_seg(tur, "cw_inlet_box"), _seg(tur, "condenser_tube_upstream"), _seg(tur, "condenser_tube"), _seg(tur, "cw_outlet_box"),
                  _seg(sit, "cw_return_pipe"), _seg(sit, "tower_riser"), _seg(sit, "tower_distribution"), _seg(sit, "tower_spray"),
                  _seg(sit, "tower_fill"), _seg(sit, "tower_rain"), _seg(sit, "tower_basin"), _seg(sit, "cw_pumps"), _seg(sit, "cw_supply_pipe")])
    out = {}
    for k, v in (("primary", prim), ("secondary", sec), ("cooling", cool)):
        out[k] = smooth_path(resample(v, 0.6), 7)
    return out


class Loops:
    """The three circuit loops as glowing tubes. update(): which one is active, the others at 25 %, optional draw fraction per loop."""

    def __init__(self, paths, strength=3.2):
        self.paths = paths
        self.layers = {k: Layer(f"loop_{k}", strength=strength) for k in paths}

    def update(self, cam, lens, active, frac=None, px=5.0, dim=0.25, lift=0.012, alpha=1.0, mix=1.0):
        """mix: 0 = every loop lit as the active one (the reveal), 1 = the others dimmed (alpha `dim`, weaker emission); in between, a smooth transition."""
        frac = frac or {}
        for k, P in self.paths.items():
            f = frac.get(k, 1.0)
            n = max(int(len(P) * f), 0)
            if n < 3:
                self.layers[k].hide()
                continue
            Q = P[:n]
            step = max(1, int(len(Q) / 2500))
            Q = Q[::step] if len(Q) > 2500 else Q
            ctr = Q[len(Q) // 2]
            # constant screen width: the radius follows the distance to the camera along the loop
            d = np.linalg.norm(Q - np.asarray(cam, float), axis=1)
            rad = 0.5 * (px[k] if isinstance(px, dict) else px) * d * (SENSOR_H / 2.0 / lens) / (FRAME_H / 2.0)
            on = (k == active) or active is None
            a = alpha if on else alpha * (1.0 - mix) + dim * mix
            self.layers[k].mat.node_tree.nodes["Emission"].inputs["Strength"].default_value = 5.0 if on else 5.0 * (1.0 - mix) + 2.4 * mix
            vd = np.asarray(cam, float) - Q
            vd /= np.linalg.norm(vd, axis=1, keepdims=True)
            Q = Q + vd * (d * lift)[:, None]       # drawn slightly toward the camera so buried pipes and walls never hide the loop
            V, F, Cc, A = tube_mesh(Q, rad, 8, color=lin(CIRCUIT_COLORS[k]))
            self.layers[k].fill(V, F, Cc, A * a)


# ---------------------------------------------------------------------------
# 1D moment of the fuel rod: radial nodes of out/fuel1d.json as concentric rings colored by the computed temperature
# ---------------------------------------------------------------------------
FUEL_RAMP = [(339.0, "#F2B134"), (540.0, "#FF6A2B"), (900.0, "#FF9C45"), (1253.0, "#FFE3A6")]


def fuel_color(t_c):
    """Temperature (degC) -> linear color: gold (rod surface, the cladding gold of the film), orange (pellet surface), warm white at the centre."""
    ts = [t for t, _ in FUEL_RAMP]
    cs = [lin(c) for _, c in FUEL_RAMP]
    t = min(max(t_c, ts[0]), ts[-1])
    for i in range(len(ts) - 1):
        if t <= ts[i + 1]:
            w = (t - ts[i]) / (ts[i + 1] - ts[i])
            return cs[i] * (1 - w) + cs[i + 1] * w
    return cs[-1]


def annulus(ra, rb, z, segs, center=(0.0, 0.0)):
    ang = np.arange(segs) * 2 * np.pi / segs
    ca, sa = np.cos(ang), np.sin(ang)
    V = np.concatenate([np.c_[center[0] + ra * ca, center[1] + ra * sa, np.full(segs, z)],
                        np.c_[center[0] + rb * ca, center[1] + rb * sa, np.full(segs, z)]])
    F = []
    for i in range(segs):
        j = (i + 1) % segs
        F += [[i, j, segs + j], [i, segs + j, segs + i]]
    return V, np.array(F, np.int32)


def wall(r, z0, z1, segs, outward=True, center=(0.0, 0.0)):
    ang = np.arange(segs) * 2 * np.pi / segs
    ca, sa = np.cos(ang), np.sin(ang)
    V = np.concatenate([np.c_[center[0] + r * ca, center[1] + r * sa, np.full(segs, z0)],
                        np.c_[center[0] + r * ca, center[1] + r * sa, np.full(segs, z1)]])
    F = []
    for i in range(segs):
        j = (i + 1) % segs
        F += [[i, j, segs + j], [i, segs + j, segs + i]] if outward else [[i, segs + j, j], [i, segs + i, segs + j]]
    return V, np.array(F, np.int32)


def fuel_cells(profile, r_pel, r_ci, r_co):
    """Cells of the radial grid: [(r_in, r_out, T, kind)] for the pellet nodes then the cladding nodes (kind 0 pellet, 1 cladding)."""
    r = np.array([p[0] for p in profile])
    T = np.array([p[1] for p in profile])
    n_pel = int(np.sum(r <= r_pel + 1e-9))
    cells = []
    for i in range(len(r)):
        if i < n_pel:
            a = 0.0 if i == 0 else 0.5 * (r[i - 1] + r[i])
            b = r_pel if i == n_pel - 1 else 0.5 * (r[i] + r[i + 1])
            kind = 0
        else:
            a = r_ci if i == n_pel else 0.5 * (r[i - 1] + r[i])
            b = r_co if i == len(r) - 1 else 0.5 * (r[i] + r[i + 1])
            kind = 1
        cells.append((a, b, T[i], kind))
    return cells


class RodSection:
    """Horizontal cross-section slab of the rod, one cell per radial node. update(n_shown, flash): the first n_shown cells exist."""

    def __init__(self, tag="fuel"):
        col = fx_collection()
        self.mat = emission_attr_material(f"rod1d_{tag}", 1.05)
        self.ob = new_object(f"rod1d_{tag}", col, self.mat)

    def update(self, cells, center, n_shown, gap, height, flash=0.0, segs=120, kind_gold=(0.95, 0.70, 0.22)):
        V, F, Cc = [], [], []
        off = 0
        n_full = int(math.floor(n_shown))
        for i, (a, b, T, kind) in enumerate(cells):
            if i >= n_full + 1:
                break
            frac = 1.0 if i < n_full else n_shown - n_full
            if frac <= 0.01:
                continue
            ra, rb = a + gap * 0.5 * (0 if i == 0 else 1), b - gap * 0.5
            if rb <= ra + 1e-6:
                continue
            col = fuel_color(T)
            top_col = col * (1.0 + 0.9 * flash * (1.0 if i == n_full - 1 else 0.0))
            vt, ft = annulus(ra, rb, 0.0, segs, center[:2])
            vt[:, 2] = center[2]
            parts = [(vt, ft, top_col)]
            for r, outward in ((rb, True), (ra, False)):
                vw, fw = wall(r, center[2] - height, center[2], segs, outward, center[:2])
                parts.append((vw, fw, col * 0.22))
            for v, f, c in parts:
                V.append(v)
                F.append(f + off)
                Cc.append(np.tile(np.r_[c, 1.0], (len(v), 1)))
                off += len(v)
        if not V:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        set_mesh(self.ob, np.concatenate(V), np.concatenate(F), {"col": (np.concatenate(Cc), "FLOAT_COLOR")}, smooth=False)


# ---------------------------------------------------------------------------
# 1D moment of the HP turbine: the 9 stages as glowing boxes (hollow cylinders), colored by the computed temperature
# ---------------------------------------------------------------------------
class StageBoxes:
    def __init__(self, tag="hp"):
        col = fx_collection()
        self.edges = Layer(f"stages_edges_{tag}", strength=4.2, col=col)
        self.fill = Layer(f"stages_fill_{tag}", strength=1.6, col=col)

    @staticmethod
    def layout(geom, xc, gap=0.03, margin=0.04):
        """(axial start, length, outer radius) of each stage box from turbine.stage_geometry (a = start from the flow origin xc)."""
        return [(xc + g["a"] + gap / 2, g["p"] - gap, g["r_tip"] + margin) for g in geom]

    def update(self, stages, boxes, axis, cam, show, px_w, fill_alpha=0.16, ring_n=72, flash=None, mix_heat=0.45):
        """show: per stage 0..1 (how lit it is). axis (y, z) of the shaft; boxes from layout()."""
        cam = np.asarray(cam, float)
        ay, az = axis
        edge_parts, fill_parts = [], []
        for i, (s, (xs, ln, r_o)) in enumerate(zip(stages, boxes)):
            a = float(show[i])
            if a <= 0.004:
                continue
            tm = 0.5 * (s["t_in_c"] + s["t_out_c"])
            col = np.array(C.temp_color_lin(tm), np.float32)
            col = col * (1 - mix_heat) + lin(HEAT) * mix_heat          # optional white so that pale stages still read as light
            ang = np.linspace(0, 2 * np.pi, ring_n + 1)
            pls, als = [], []
            for x in (xs, xs + ln):
                pls.append(np.stack([np.full_like(ang, x), ay + r_o * np.cos(ang), az + r_o * np.sin(ang)], 1))
                als.append(np.full(len(ang), a))
            for k in range(8):
                th = 2 * np.pi * k / 8 + 0.3
                pls.append(np.array([[xs, ay + r_o * np.cos(th), az + r_o * np.sin(th)], [xs + ln, ay + r_o * np.cos(th), az + r_o * np.sin(th)]]))
                als.append(np.full(2, a * 0.8))
            wd = [px_w * (1.0 if j < 2 else 0.7) for j in range(len(pls))]
            edge_parts.append(ribbons(pls, wd, als, col, cam))
            # fill: the cylinder shell between the two end rings
            m = ring_n
            V = np.concatenate([np.stack([np.full(m + 1, xs), ay + r_o * np.cos(ang), az + r_o * np.sin(ang)], 1),
                                np.stack([np.full(m + 1, xs + ln), ay + r_o * np.cos(ang), az + r_o * np.sin(ang)], 1)])
            F = []
            for j in range(m):
                F += [[j, j + 1, m + 1 + j + 1], [j, m + 1 + j + 1, m + 1 + j]]
            fill_parts.append((V, np.array(F, np.int32), np.tile(np.r_[col, 1.0], (len(V), 1)), np.full(len(V), fill_alpha * a)))
        self.edges.fill(*merge(edge_parts))
        self.fill.fill(*merge(fill_parts))


# ---------------------------------------------------------------------------
# Tube wall cut lengthwise (relay moments): half tubes with their cut faces on one plane
# ---------------------------------------------------------------------------
def half_tube(origin, w, n, ax, r_i, r_o, length, segs=40, back_only=True):
    """Tube whose axis lies on the cut plane. origin: a point of the axis (centre of the length), w: in-plane direction across the tube,
    n: plane normal pointing to the kept half (away from the camera), ax: axis direction. Returns (surface verts, tris), (cut verts, tris).
    back_only=False gives the whole tube (no cut)."""
    origin, w, n, ax = [np.asarray(v, float) for v in (origin, w, n, ax)]
    th = np.linspace(0.0, np.pi if back_only else 2 * np.pi, segs + 1)
    z = np.array([-0.5 * length, 0.5 * length])
    V, F = [], []
    off = 0
    for r, flip in ((r_o, False), (r_i, True)):
        for zz in z:
            V.append(origin + zz * ax + r * (np.cos(th)[:, None] * w + np.sin(th)[:, None] * n))
        for j in range(segs):
            a, b = off + j, off + j + 1
            c, d = off + segs + 1 + j, off + segs + 1 + j + 1
            F += [[a, d, b], [a, c, d]] if flip else [[a, b, d], [a, d, c]]
        off += 2 * (segs + 1)
    surf = (np.concatenate(V), np.array(F, np.int32))
    cut_v, cut_f = [], []
    off = 0
    if back_only:
        for sgn in (1, -1):
            a0 = origin + sgn * r_i * w
            a1 = origin + sgn * r_o * w
            cut_v += [a0 - 0.5 * length * ax, a1 - 0.5 * length * ax, a1 + 0.5 * length * ax, a0 + 0.5 * length * ax]
            cut_f += [[off, off + 1, off + 2], [off, off + 2, off + 3]] if sgn > 0 else [[off, off + 2, off + 1], [off, off + 3, off + 2]]
            off += 4
    return surf, (np.array(cut_v).reshape(-1, 3), np.array(cut_f, np.int32).reshape(-1, 3))


def boil_bubbles(rng, n, lo, hi, accept, rmin=0.0002, rmax=0.0016):
    """Positions and radii of the static boiling bubbles (rim only, drawn with ring_mesh)."""
    pts, rad = [], []
    tries = 0
    while len(pts) < n and tries < 40000:
        tries += 1
        q = lo + (hi - lo) * rng.random(3)
        r = rmin + (rmax - rmin) * rng.random() ** 2.2
        if accept(q, r) and all(np.linalg.norm(q - p) > r + rr + 0.0002 for p, rr in zip(pts, rad)):
            pts.append(q)
            rad.append(r)
    return np.array(pts), np.array(rad)


# ---------------------------------------------------------------------------
# 3D CFD moment: the real cut cells of the OpenFOAM mesh (out/mesh/*_slice.json), the computed field, animated streamlines
# ---------------------------------------------------------------------------
FLOW_RAMP = [(0.0, "#0B2A4A"), (0.30, "#1E6FD9"), (0.62, "#19C3C3"), (1.0, "#EAF7F5")]      # velocity, sequential, cool family
MESH_COLOR = "#8FA6C4"
MESH_HI = "#E3EEFF"
STREAM_COLOR = "#CFEFFF"


def ramp_color(u, stops):
    u = min(max(float(u), 0.0), 1.0)
    for (u0, c0), (u1, c1) in zip(stops, stops[1:]):
        if u <= u1:
            w = (u - u0) / (u1 - u0)
            return lin(c0) * (1 - w) + lin(c1) * w
    return lin(stops[-1][1])


def ramp_colors(u, stops):
    return np.array([ramp_color(x, stops) for x in u], np.float32)


def stretched_temp_color(t_c, lo, hi):
    """Heat cascade of the film stretched on [lo, hi] degC (the tower air spans 12 to 34 degC only): lo -> 15 degC blue, hi -> 230 degC warm white."""
    return np.array(C.temp_color_lin(15.0 + (min(max(t_c, lo), hi) - lo) / (hi - lo) * (230.0 - 15.0)), np.float32)


class MeshSlice:
    """Slice of a CFD mesh: edges (thin lines), cells (field colors). Both are rebuilt per frame from numpy arrays."""

    def __init__(self, path, field="U_mag", tag="vessel", palette="flow"):
        import json
        d = json.load(open(path))
        self.d = d
        self.cells_total = d["cells_total"]
        self.V = np.array(d["vertices"], np.float32)
        self.E = np.array(d["edges"], np.int32)
        self.axis = np.array(d["reveal_axis"], np.float32)
        self.field_name = field
        vals = np.array(d["fields"][field], np.float32)
        lo, hi = d["ranges"].get(field, [float(vals.min()), float(vals.max())]) if field in d["ranges"] else (float(vals.min()), float(vals.max()))
        self.range = (lo, hi)
        if palette == "flow":
            u = np.clip((vals - lo) / (hi - lo), 0, 1) ** 0.6              # a little gamma so that the slow cells are not all black
            self.cell_rgb = ramp_colors(u, FLOW_RAMP)
        else:
            lo = 15.0                                                        # ambient air: cells at ambient stay transparent
            self.range = (lo, hi)
            self.cell_rgb = np.array([stretched_temp_color(v, lo, hi) for v in vals], np.float32)
            x = np.clip((vals - (lo + 0.3)) / 1.7, 0, 1)
            self.cell_alpha = x * x * (3 - 2 * x)
        # triangle fan of every cell, one color per cell; non indexed (3 vertices per triangle)
        tri_idx, tri_cell = [], []
        for ci, f in enumerate(d["faces"]):
            for k in range(1, len(f) - 1):
                tri_idx.append((f[0], f[k], f[k + 1]))
                tri_cell.append(ci)
        if not hasattr(self, "cell_alpha"):
            self.cell_alpha = np.ones(len(vals), np.float32)
        self.T = np.array(tri_idx, np.int32)
        self.T_cell = np.array(tri_cell, np.int32)
        sv = self.V @ self.axis
        self.s_lo, self.s_hi = float(sv.min()), float(sv.max())
        self.s_edge = 0.5 * (sv[self.E[:, 0]] + sv[self.E[:, 1]])
        self.s_tri = sv[self.T].mean(axis=1)
        col = fx_collection()
        self.edges = Layer(f"mesh_edges_{tag}", strength=1.5, col=col)
        self.field = Layer(f"mesh_field_{tag}", strength=1.05, col=col)

    def update(self, cam, lens, sweep=1.0, field_alpha=0.0, edge_alpha=1.0, px=3.0, band=0.06, field_sweep=None, lift=0.0, edge_dim=1.0):
        """sweep: fraction of the height (reveal axis) that is drawn, with a brighter leading edge. field_alpha 0..1 opacity of the field.
        field_sweep: if given, the field is revealed by the same kind of front instead of a global fade. lift: draw toward the camera (m)."""
        cam = np.asarray(cam, np.float32)
        span = self.s_hi - self.s_lo
        front = self.s_lo + span * sweep
        vis = np.clip((front - self.s_edge) / (0.012 * span + 1e-9), 0, 1)
        lead = np.exp(-(((front - self.s_edge) / (band * span)) ** 2)) * (sweep < 0.999)
        a_e = np.clip(edge_alpha * edge_dim * vis * (0.55 + 0.45 * lead), 0, 1)
        keep = a_e > 0.01
        Vw = self.V
        if lift:
            vd = cam[None, :] - Vw
            vd /= np.linalg.norm(vd, axis=1, keepdims=True)
            Vw = Vw + vd * lift
        if keep.any() and edge_alpha > 0.004:
            e = self.E[keep]
            a, b = Vw[e[:, 0]], Vw[e[:, 1]]
            mid = 0.5 * (a + b)
            dvec = b - a
            view = mid - cam
            side = np.cross(dvec, view)
            side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
            wpx_ = float(np.linalg.norm(mid.mean(axis=0) - cam)) * (SENSOR_H / 2.0 / lens) / (FRAME_H / 2.0)
            hw = 0.5 * px * wpx_
            q = np.stack([a - side * hw, a + side * hw, b + side * hw, b - side * hw], axis=1)       # (m, 4, 3)
            m = len(e)
            V = q.reshape(-1, 3)
            base = (np.arange(m) * 4)[:, None]
            F = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]).astype(np.int32)
            c = lin(MESH_COLOR)[None, :] * (1 - lead[keep, None]) + lin(MESH_HI)[None, :] * lead[keep, None]
            C4 = np.repeat(np.c_[c, np.ones(m)], 4, axis=0)
            A = np.repeat(a_e[keep], 4)
            self.edges.fill(V, F, C4, A, smooth=False)
        else:
            self.edges.hide()
        if field_alpha > 0.004:
            tri = self.T
            if field_sweep is not None:
                fr = self.s_lo + span * field_sweep
                al = np.clip((fr - self.s_tri) / (0.03 * span), 0, 1) * field_alpha
            else:
                al = np.full(len(tri), field_alpha)
            al = al * self.cell_alpha[self.T_cell]
            kt = al > 0.004
            tri = tri[kt]
            V = Vw[tri].reshape(-1, 3)
            F = np.arange(len(V), dtype=np.int32).reshape(-1, 3)
            col = self.cell_rgb[self.T_cell[kt]]
            C4 = np.repeat(np.c_[col, np.ones(len(col))], 3, axis=0)
            A = np.repeat(al[kt], 3)
            self.field.fill(V, F, C4, A, smooth=False)
        else:
            self.field.hide()


class Streamlines:
    """Thin glowing dashes that flow along the computed streamlines (real geometry, real speed times a display factor)."""

    def __init__(self, path, tag="vessel", color=STREAM_COLOR, strength=3.2, max_lines=None):
        import json
        d = json.load(open(path))
        self.lines = []
        for ln in d["lines"][:max_lines]:
            P = np.array(ln["points"], float)
            if len(P) < 3:
                continue
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            sp = np.array(ln.get("speed", [1.0] * len(P)), float)
            self.lines.append((P, s, float(np.mean(sp)) if len(sp) else 1.0))
        self.color = lin(color)
        self.layer = Layer(f"streams_{tag}", strength=strength, col=fx_collection())

    def update(self, t, cam, lens, alpha=1.0, dash=0.5, period=1.4, px=3.2, speed_scale=1.0, n_pts=9, window=None, slab=None, stride=1):
        """t: display time (s). Dashes advance at speed_scale x the mean speed of their line. window: optional (lo, hi) of z to keep."""
        if alpha <= 0.004:
            self.layer.hide()
            return
        pls, wds, als = [], [], []
        wpx_ = None
        for li, (P, s, v) in enumerate(self.lines):
            if li % stride:
                continue
            L = s[-1]
            ph = (v * speed_scale * t) % period
            k0 = -1
            starts = np.arange(ph - period, L, period)
            for st in starts:
                a0, a1 = st, st + dash
                if a1 < 0 or a0 > L:
                    continue
                ss = np.clip(np.linspace(a0, a1, n_pts), 0, L)
                pts = np.stack([np.interp(ss, s, P[:, k]) for k in range(3)], axis=1)
                u = np.linspace(0, 1, n_pts)
                al = np.sin(np.pi * u) ** 0.7 * alpha
                if a0 < 0:
                    al = al * np.clip((ss - 0) / max(dash * 0.5, 1e-9), 0, 1)
                if a1 > L:
                    al = al * np.clip((L - ss) / max(dash * 0.5, 1e-9), 0, 1)
                if window is not None and not (window[0] <= pts[:, 2].mean() <= window[1]):
                    continue
                if slab is not None:
                    dist_pl = np.abs((pts - np.asarray(slab[1])) @ np.asarray(slab[0]))
                    if dist_pl.mean() > slab[2]:
                        continue
                    al = al * np.clip(1.0 - dist_pl / slab[2], 0.25, 1.0)
                pls.append(pts)
                if wpx_ is None:
                    wpx_ = float(np.linalg.norm(pts.mean(axis=0) - np.asarray(cam, float))) * (SENSOR_H / 2.0 / lens) / (FRAME_H / 2.0)
                wds.append(px * wpx_)
                als.append(al)
        self.layer.fill(*ribbons(pls, wds, als, self.color, cam))
