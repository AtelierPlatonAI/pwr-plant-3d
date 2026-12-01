"""Turbine island of the whole plant film: turbine hall, turbine generator, MSR, condensers, feedwater train.

Standalone:
  blender -b --factory-startup -P blender/plant/turbine.py -- --still NAME [--preview] [--samples N] [--no-render]
  NAME in exterior | cutaway | hp_blades | lp_last_stage | condenser_cut | handoff2 (writes out/stills/turbine_<NAME>.png)
As a module: build(mats) -> {"paths": {...}, "points": {...}} (spec/plant.md).

All dimensions come from data/plant.json (PL) at run time; values added here live in params_turbine.json ({v, st, src}).
Frame: z up, shaft along +x (HP end toward the containment), south = -y (cutaway side).
"""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common as C  # noqa: E402
from common import PL, ROOT, arg, coll, put  # noqa: E402

L3 = C.L3
hex_lin = L3.hex_lin
MOD = "turbine"
Q = L3.Params(os.path.join(HERE, "params_turbine.json"))
V3 = Vector


# ---------------------------------------------------------------------------
# Layout (everything derived from plant.json)
# ---------------------------------------------------------------------------
class Lay:
    pass


def make_layout():
    lay = Lay()
    tb = "site.turbine_building."
    lay.bx, lay.by = PL(tb + "center_xy")
    lay.blen, lay.bwid, lay.bhgt = PL(tb + "length"), PL(tb + "width"), PL(tb + "height_above_grade")
    lay.x0, lay.x1 = lay.bx - lay.blen / 2, lay.bx + lay.blen / 2
    lay.y0, lay.y1 = lay.by - lay.bwid / 2, lay.by + lay.bwid / 2
    lay.grade = C.GRADE_Z
    lay.deck = lay.grade + PL(tb + "operating_floor_above_grade")
    off = PL(tb + "shaft_xy_offset")
    lay.ax_y = lay.by + off[1]
    lay.shaft_z = lay.grade + PL(tb + "shaft_above_grade")
    lay.roof = lay.grade + lay.bhgt
    s = PL("turbine.train_center_s")
    lay.order = list(PL("turbine.train_order"))
    lay.xc = {k: lay.bx + off[0] + s[k] for k in lay.order}
    lay.lps = [k for k in lay.order if k.startswith("lp")]
    lay.conn = {k: V3(PL("site.connections." + k)) for k in
                ("main_steam_entry", "feedwater_exit", "cw_return_exit", "cw_supply_entry")}
    # turbines
    lay.hp_len = PL("turbine.hp.casing_length")
    lay.hp_ro = PL("turbine.hp.casing_outer_radius")
    lay.lp_len = PL("turbine.lp.casing_length")
    lay.lp_wid = PL("turbine.lp.casing_width")
    lay.lp_up = PL("turbine.lp.casing_height_above_shaft")
    lay.lp_drop = Q("lp_flange_drop", 4.0, "LP exhaust flange below the shaft axis (m), integrator estimate")
    lay.flange_z = lay.shaft_z - lay.lp_drop
    lay.gen_len, lay.gen_d = PL("turbine.generator.length"), PL("turbine.generator.diameter")
    lay.exc_len = Q("exciter_length", 4.0, "exciter housing length (m), estimate")
    lay.exc_d = Q("exciter_diameter", 2.4, "exciter housing diameter (m), estimate")
    # pit around the train, deck strips either side
    lay.pit_hw = Q("pit_half_width", 11.0, "half width of the turbine pit (m), estimate")
    lay.pit_x0 = lay.xc["hp"] - lay.hp_len / 2 - 5.0
    lay.pit_x1 = lay.xc["exciter"] + lay.exc_len / 2 + 3.0
    # condenser
    lay.cd_w = PL("condenser.shell_width")
    lay.cd_h = PL("condenser.shell_height")
    lay.cd_len = PL("condenser.tube_length")
    lay.cd_n = len(lay.lps)
    lay.cd_tubes = int(PL("condenser.tube_count_per_shell"))
    lay.tube_od, lay.tube_wall = PL("condenser.tube_od"), PL("condenser.tube_wall")
    lay.hotwell_bottom = lay.flange_z - lay.cd_h
    lay.bundle_top = lay.flange_z - Q("bundle_top_below_flange", 11.5, "bundle top below the LP flange (m), estimate")
    lay.cd_ycut = lay.ax_y + Q("condenser_cut_y", -1.0, "south shell half removed for y < ax_y + this (m)")
    lay.pipe_z = lay.grade - PL("site.cw_pipe_depth_below_grade")
    lay.pipe_r = PL("circulating_water.pipe_id") / 2
    # MSR
    lay.msr_n = int(PL("msr.count"))
    lay.msr_len, lay.msr_d = PL("msr.length"), PL("msr.diameter")
    lay.msr_y = Q("msr_offset_y", 15.0, "MSR axis offset from the shaft line (m), estimate")
    lay.msr_z = lay.deck + 1.3 + lay.msr_d / 2
    return lay


LAY = None  # set in build()


# ---------------------------------------------------------------------------
# Numpy mesh builder: many primitives in one object, one material index per primitive
# ---------------------------------------------------------------------------
class MB:
    def __init__(self):
        self.vs, self.fs, self.ms = [], [], []
        self.n = 0

    def add(self, V, F, mat=0):
        V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
        F = np.asarray(F, dtype=np.int64)
        if F.shape[1] == 4:
            F = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]], axis=0)
        self.vs.append(V)
        self.fs.append(F + self.n)
        self.ms.append(np.full(len(F), mat, dtype=np.int32))
        self.n += len(V)

    def extend(self, other):
        self.vs += other.vs
        self.fs += [f + self.n for f in other.fs]
        self.ms += other.ms
        self.n += other.n

    def empty(self):
        return self.n == 0

    def finish(self, name, mats, module=MOD, part="interior", smooth=True, sharp=40, origin=None, bevel=0.0):
        V = np.concatenate(self.vs) if self.vs else np.zeros((0, 3))
        F = np.concatenate(self.fs) if self.fs else np.zeros((0, 3), dtype=np.int64)
        M = np.concatenate(self.ms) if self.ms else np.zeros(0, dtype=np.int32)
        if origin is not None:
            V = V - np.asarray(origin, dtype=np.float64)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.ravel().astype(np.float32))
        nf = len(F)
        me.loops.add(nf * 3)
        me.loops.foreach_set("vertex_index", F.ravel().astype(np.int32))
        me.polygons.add(nf)
        me.polygons.foreach_set("loop_start", np.arange(nf, dtype=np.int32) * 3)
        me.polygons.foreach_set("material_index", M)
        me.update(calc_edges=True)
        for m in mats:
            me.materials.append(m)
        if smooth and nf:
            me.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
            try:
                me.set_sharp_from_angle(angle=math.radians(sharp))
            except Exception as exc:  # noqa: BLE001
                print("[turbine] sharp skipped", exc)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        if origin is not None:
            ob.location = Vector(origin)
        if bevel > 0:
            b = ob.modifiers.new("bevel", "BEVEL")
            b.width = bevel
            b.segments = 2
            b.limit_method = "ANGLE"
            b.angle_limit = math.radians(40)
        put(ob, module, part)
        return ob


def surf(P, closed_v=True):
    """Faces of a grid of points P (nu, nv, 3): quads between consecutive rows, wrapped in v if closed."""
    nu, nv = P.shape[:2]
    V = P.reshape(-1, 3)
    idx = np.arange(nu * nv).reshape(nu, nv)
    v2 = np.roll(idx, -1, axis=1)
    if closed_v:
        F = np.stack([idx[:-1], v2[:-1], v2[1:], idx[1:]], axis=-1).reshape(-1, 4)
    else:
        F = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], axis=-1).reshape(-1, 4)
    return V, F


def box_arrays(c, size, rot=None):
    c = np.asarray(c, float)
    h = np.asarray(size, float) / 2
    sg = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    V = sg * h
    if rot is not None:
        V = V @ np.asarray(rot).T
    V = V + c
    F = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    return V, F


def mb_box(mb, c, size, mat=0, rot=None):
    V, F = box_arrays(c, size, rot)
    mb.add(V, F, mat)


def frame_of(axis):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(a, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return a, e1, e2


def mb_cyl(mb, p0, p1, r, mat=0, sides=24, caps=True, r1=None):
    """Cylinder (or cone when r1 is given) from p0 to p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    a, e1, e2 = frame_of(p1 - p0)
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    r1 = r if r1 is None else r1
    P = np.stack([p0 + ring * r, p1 + ring * r1])
    V, F = surf(P)
    mb.add(V, F, mat)
    if caps:
        for p, rr, rev in ((p0, r, True), (p1, r1, False)):
            if rr <= 0:
                continue
            Vc = np.vstack([p, p + ring * rr])
            fa = np.array([[0, 1 + i, 1 + (i + 1) % sides] for i in range(sides)])
            if rev:
                fa = fa[:, ::-1]
            mb.add(Vc, fa, mat)


def mb_revolve(mb, prof, origin, axis=(1, 0, 0), mat=0, seg=48, a0=0.0, a1=2 * math.pi, closed_cap=False):
    """Revolve an open profile [(a, r), ...] (a = along the axis, r = radius) around an axis through origin."""
    ax, e1, e2 = frame_of(axis)
    prof = np.asarray(prof, float)
    t = np.linspace(a0, a1, seg + 1 if abs((a1 - a0) - 2 * np.pi) > 1e-6 else seg, endpoint=abs((a1 - a0) - 2 * np.pi) > 1e-6)
    ring = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    P = np.asarray(origin, float) + prof[:, 0, None, None] * ax + prof[:, 1, None, None] * ring[None]
    V, F = surf(P, closed_v=abs((a1 - a0) - 2 * np.pi) < 1e-6)
    mb.add(V, F, mat)
    return P


def mb_revolve_poly(mb, poly, xc, lay, ang0=None, ang1=None, mat=0, mat_cut=1, seg=96, yz=None):
    """Closed polygon [(a, r), ...] revolved around the shaft axis (x) from angle ang0 to ang1 (phi from +y toward +z).
    Full turn when no angles are given; otherwise the two end caps (cut faces) are added with material mat_cut."""
    poly = np.asarray(poly, float)
    full = ang0 is None
    if full:
        ang0, ang1 = 0.0, 2 * math.pi
    nseg = seg if full else max(int(seg * (ang1 - ang0) / (2 * math.pi)), 8)
    t = np.linspace(ang0, ang1, nseg, endpoint=False) if full else np.linspace(ang0, ang1, nseg + 1)
    ring = np.stack([np.zeros_like(t), np.cos(t), np.sin(t)], axis=1)
    org = np.array([xc, lay.ax_y, lay.shaft_z] if yz is None else [xc, yz[0], yz[1]])
    P = org + poly[:, 0, None, None] * np.array([1.0, 0, 0]) + poly[:, 1, None, None] * ring[None]
    Pc = np.concatenate([P, P[:1]], axis=0)  # close the polygon
    V, F = surf(Pc, closed_v=full)
    mb.add(V, F, mat)
    if not full:
        for tt in (ang0, ang1):
            q = org + poly[:, 0, None] * np.array([1.0, 0, 0]) + poly[:, 1, None] * np.array([0, math.cos(tt), math.sin(tt)])
            from mathutils import geometry as mg
            tr = mg.tessellate_polygon([[Vector(v) for v in q]])
            tr = np.array(tr)
            if tt == ang0:
                tr = tr[:, ::-1]
            mb.add(q, tr, mat_cut)


def mb_sweep(mb, pts, r, mat=0, sides=16, caps=True, r_fn=None):
    """Tube along polyline points (n, 3) (parallel transport frame)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    tan = np.gradient(pts, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    ref = np.array([0, 0, 1.0]) if abs(tan[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    nrm = np.cross(tan[0], ref)
    nrm /= np.linalg.norm(nrm)
    ts = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    P = np.zeros((n, sides, 3))
    for i in range(n):
        nrm = nrm - tan[i] * nrm.dot(tan[i])
        nrm /= np.linalg.norm(nrm)
        b = np.cross(tan[i], nrm)
        rr = r if r_fn is None else r_fn(i / max(n - 1, 1))
        P[i] = pts[i] + (np.cos(ts)[:, None] * nrm + np.sin(ts)[:, None] * b) * rr
    V, F = surf(P)
    mb.add(V, F, mat)
    if caps:
        for i, rev in ((0, True), (n - 1, False)):
            Vc = np.vstack([pts[i], P[i]])
            fa = np.array([[0, 1 + k, 1 + (k + 1) % sides] for k in range(sides)])
            if rev:
                fa = fa[:, ::-1]
            mb.add(Vc, fa, mat)


def pipe_pts(points, bend_r, step=0.12):
    pts, _ = L3.fillet_polyline([V3(p) for p in points], bend_r, step)
    return [np.array(p) for p in pts]


def mb_pipe(mb, points, r, mat=0, bend=None, sides=18, flanges=True, flange_mat=None, flange_every=7.0):
    """Pipe along a polyline with rounded corners; optional flange rings every `flange_every` m."""
    bend = bend if bend is not None else r * 2.2
    pts = np.array(pipe_pts(points, bend))
    mb_sweep(mb, pts, r, mat, sides)
    if flanges:
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        tot = cum[-1]
        k = max(int(tot / flange_every), 0)
        for j in range(1, k + 1):
            s = tot * j / (k + 1)
            i = int(np.searchsorted(cum, s))
            i = min(max(i, 1), len(pts) - 2)
            tv = pts[i + 1] - pts[i - 1]
            tv /= np.linalg.norm(tv)
            mb_cyl(mb, pts[i] - tv * 0.07, pts[i] + tv * 0.07, r * 1.14, flange_mat if flange_mat is not None else mat, 20)
    return pts


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_mats(base):
    m = dict(base)
    P_ = C.P
    m["cut"] = L3.principled("cut_turbine", "#7E8691", 0.0, 0.72)
    m["rotor"] = L3.principled("rotor_steel", "#8B939E", 1.0, 0.30)
    m["blade"] = L3.principled("blade_steel", "#A5ADB8", 1.0, 0.24)
    m["casing"] = L3.principled("casing_steel", "#4A515B", 0.9, 0.46)
    m["lagging"] = L3.principled("lagging", "#8A929C", 0.8, 0.52)
    m["gen_paint"] = L3.principled("gen_paint", "#3D4B5C", 0.35, 0.42)
    m["paint_green"] = L3.principled("paint_green", "#41584F", 0.3, 0.5)
    m["crane"] = L3.principled("crane_paint", "#B08A2E", 0.2, 0.55)
    m["safety"] = L3.principled("safety_paint", "#C9A227", 0.2, 0.5)
    m["pipe_dark"] = L3.principled("pipe_dark", "#2E343C", 0.85, 0.5)
    m["brass"] = L3.principled("brass", "#B08D57", 1.0, 0.32)
    m["copper_tube"] = L3.principled("tube_steel", "#C9CFD7", 0.75, 0.32)
    m["water"] = water_material()
    m["film"] = film_material()
    m["floor"] = C.concrete("floor_concrete", "#6F6E6A", scale=0.12, variation=0.05)
    m["glass_dark"] = L3.principled("glass_dark", "#10161E", 0.0, 0.1)
    m["door"] = L3.principled("door_paint", "#3E4650", 0.5, 0.5)
    m["louvre"] = L3.principled("louvre", "#4D555F", 0.7, 0.5)
    m["skylight"] = skylight_material()
    m["grating"] = L3.principled("grating", "#2A3038", 0.9, 0.55)
    return m


def water_material():
    mat = bpy.data.materials.new("water_clear")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*C.temp_color_lin(26.0), 1)
    b.inputs["Roughness"].default_value = 0.02
    b.inputs["Transmission Weight"].default_value = 0.9
    b.inputs["IOR"].default_value = 1.33
    return mat


def film_material():
    mat = bpy.data.materials.new("condensate_film")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.82, 0.93, 0.97, 1)
    b.inputs["Roughness"].default_value = 0.03
    b.inputs["Transmission Weight"].default_value = 0.85
    b.inputs["IOR"].default_value = 1.33
    return mat


def skylight_material():
    mat = bpy.data.materials.new("skylight")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*hex_lin("#9FB4C8"), 1)
    b.inputs["Roughness"].default_value = 0.15
    try:
        b.inputs["Emission Color"].default_value = (*hex_lin("#6C8199"), 1)
        b.inputs["Emission Strength"].default_value = 0.25
    except Exception:  # noqa: BLE001
        pass
    return mat


# ---------------------------------------------------------------------------
# Blades (unrolled section -> 3D), stage tables
# ---------------------------------------------------------------------------
def camber_t(xi, psi_in, psi_out):
    """Tangential offset of the camber line / axial chord, camber angle linear in xi."""
    b = psi_out - psi_in
    xi = np.asarray(xi, float)
    if abs(b) < 1e-6:
        return np.tan(psi_in) * xi
    psi = psi_in + b * xi
    return -(np.log(np.cos(psi)) - np.log(np.cos(psi_in))) / b


def section_poly(cx, psi_in, psi_out, tk, m=6):
    """Closed blade section in the unrolled plane (X axial, S tangential), LE at the origin: (2m, 2)."""
    k = np.arange(m + 1)
    xi = 0.5 * (1 - np.cos(np.pi * k / m))
    t = camber_t(xi, psi_in, psi_out) * cx
    psi = psi_in + (psi_out - psi_in) * xi
    yt = tk * cx * 5 * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi ** 2 + 0.2843 * xi ** 3 - 0.1036 * xi ** 4)
    X = xi * cx
    up = np.stack([X - yt * np.sin(psi), t + yt * np.cos(psi)], axis=1)
    lo = np.stack([X + yt * np.sin(psi), t - yt * np.cos(psi)], axis=1)
    return np.concatenate([up, lo[-2:0:-1]], axis=0)


class Row:
    """One blade row (stator or rotor) of one flow: geometry + generated blades."""

    def __init__(self, kind, a0, cx, r_hub, r_tip, psi_in, psi_out, twist_in=0.0, twist_out=0.0, taper=(1.0, 1.0),
                 tk=0.16, n=0, phi_ref=0.0, sign=1, n_span=3):
        self.kind, self.a0, self.cx, self.r_hub, self.r_tip = kind, a0, cx, r_hub, r_tip
        self.psi_in, self.psi_out = math.radians(psi_in), math.radians(psi_out)
        self.tw_in, self.tw_out = math.radians(twist_in), math.radians(twist_out)
        self.taper, self.tk, self.n, self.sign, self.n_span = taper, tk, n, sign, n_span
        self.phi_ref = phi_ref  # angle of the first blade's leading edge (rad)
        self.r_mean = 0.5 * (r_hub + r_tip)

    def span(self):
        s = np.linspace(0, 1, self.n_span)
        r = self.r_hub + (self.r_tip - self.r_hub) * s
        cx = self.cx * (self.taper[0] + (self.taper[1] - self.taper[0]) * s)
        pin = self.psi_in + self.tw_in * (s - 0.5)
        pout = self.psi_out + self.tw_out * (s - 0.5)
        return s, r, cx, pin, pout

    def mid_poly(self):
        """Section at mid span in unrolled metres (X from the LE, S from the blade reference line)."""
        return section_poly(self.cx, self.psi_in, self.psi_out, self.tk, 8)

    def pitch(self):
        return 2 * math.pi * self.r_mean / self.n

    def arrays(self, xc, lay, keep=None):
        """Vertices (nb, ns, np, 3) and one-blade triangle list. keep(phi) -> bool filters blades (stators)."""
        s, r, cx, pin, pout = self.span()
        phis = self.phi_ref + 2 * math.pi * np.arange(self.n) / self.n
        if keep is not None:
            phis = np.array([p for p in phis if keep(p)])
        if len(phis) == 0:
            return None, None
        polys = [section_poly(cx[i], pin[i], pout[i], self.tk, 6) for i in range(len(s))]
        npol = len(polys[0])
        nb, ns = len(phis), len(s)
        V = np.zeros((nb, ns, npol, 3))
        for i in range(ns):
            X = xc + self.sign * (self.a0 + polys[i][:, 0])
            ang = phis[:, None] + polys[i][None, :, 1] / r[i]
            V[:, i, :, 0] = X[None, :]
            V[:, i, :, 1] = lay.ax_y + r[i] * np.cos(ang)
            V[:, i, :, 2] = lay.shaft_z + r[i] * np.sin(ang)
        # one-blade faces: side grid + two fan caps
        idx = np.arange(ns * npol).reshape(ns, npol)
        nxt = np.roll(idx, -1, axis=1)
        quads = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], axis=-1).reshape(-1, 4)
        tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        cap0 = np.array([[idx[0, 0], idx[0, j], idx[0, j + 1]] for j in range(1, npol - 1)])
        cap1 = np.array([[idx[-1, 0], idx[-1, j + 1], idx[-1, j]] for j in range(1, npol - 1)])
        tri = np.concatenate([tris, cap0, cap1])
        # orientation check on the first blade (signed volume)
        v = V[0].reshape(-1, 3)
        vol = np.einsum("ij,ij->i", v[tri[:, 0]], np.cross(v[tri[:, 1]], v[tri[:, 2]])).sum()
        if vol < 0:
            tri = tri[:, ::-1]
        return V, tri


def add_row(mb, row, xc, lay, mat, keep=None):
    V, tri = row.arrays(xc, lay, keep)
    if V is None:
        return 0
    nb = V.shape[0]
    per = V.shape[1] * V.shape[2]
    Vf = V.reshape(-1, 3)
    F = (tri[None, :, :] + (np.arange(nb) * per)[:, None, None]).reshape(-1, 3)
    mb.add(Vf, F, mat)
    return len(F)


def load_stage_table(section):
    """Per stage (mean radius, blade height) of 'hp' or 'lp' from out/secondary1d.json 'stages' when it exists."""
    path = os.path.join(ROOT, "out", "secondary1d.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            st = json.load(fh).get("stages")
        rows = st if isinstance(st, list) else (st.get(section) or st.get(section + "_turbine")) if isinstance(st, dict) else None
        out = []
        for e in rows or []:
            sec = str(e.get("turbine", e.get("section", e.get("name", section)))).lower()
            if not sec.startswith(section):
                continue
            rm = e.get("mean_radius", e.get("r_mean", e.get("mean_radius_m")))
            bh = e.get("blade_height", e.get("blade_height_m", e.get("h")))
            if rm is None or bh is None:
                continue
            out.append(dict(r=float(rm), h=float(bh), ax=e.get("axial_length_m"), sw=e.get("swirl_angle_deg")))
        return out or None
    except Exception as exc:  # noqa: BLE001
        print("[turbine] secondary1d stages ignored:", exc)
        return None


def stage_geometry(sec):
    """List of dicts per stage of one flow: a (axial start from the flow origin), p (axial pitch), r_hub, r_tip, r_mean, h."""
    if sec == "hp":
        N = int(PL("turbine.hp.stages_per_flow"))
        d0, d1 = PL("turbine.hp.mean_diameter_first"), PL("turbine.hp.mean_diameter_last")
        h0, h1 = PL("turbine.hp.blade_height_first"), PL("turbine.hp.blade_height_last")
        a_in = Q("hp_inlet_chamber", 0.6, "half length of the central steam chamber of the HP (m)")
        a_end = PL("turbine.hp.casing_length") / 2 - Q("hp_end_margin", 0.55, "axial length kept for the HP end glands (m)")
        r_mean = [0.5 * (d0 + (d1 - d0) * i / max(N - 1, 1)) for i in range(N)]
        hh = [h0 * (h1 / h0) ** (i / max(N - 1, 1)) for i in range(N)]
        rh = [r - h / 2 for r, h in zip(r_mean, hh)]
        pit = [(a_end - a_in) / N] * N
    else:
        N = int(PL("turbine.lp.stages_per_flow"))
        d0 = PL("turbine.lp.first_stage_mean_diameter")
        h0, hl = PL("turbine.lp.first_stage_blade_height"), PL("turbine.lp.last_stage_blade_length")
        r_tip_l = PL("turbine.lp.last_stage_tip_diameter") / 2
        a_in = Q("lp_inlet_chamber", 0.9, "half length of the central steam chamber of one LP (m)")
        a_end = PL("turbine.lp.casing_length") / 2 - Q("lp_exhaust_length", 1.15, "axial length of the LP exhaust diffuser (m)")
        hh = [h0 * (hl / h0) ** (i / max(N - 1, 1)) for i in range(N)]
        hub0, hub1 = d0 / 2 - h0 / 2, r_tip_l - hl
        rh = [hub0 + (hub1 - hub0) * i / max(N - 1, 1) for i in range(N)]
        r_mean = [a + h / 2 for a, h in zip(rh, hh)]
        g = Q("lp_pitch_growth", 1.2, "axial pitch growth stage to stage of the LP")
        w = np.array([g ** i for i in range(N)])
        pit = list((a_end - a_in) * w / w.sum())
    tab = load_stage_table(sec)
    swirl = [None] * N
    if tab and len(tab) >= N:
        for i in range(N):
            r_mean[i], hh[i], swirl[i] = tab[i]["r"], tab[i]["h"], tab[i]["sw"]
            rh[i] = r_mean[i] - hh[i] / 2
        if all(tab[i]["ax"] for i in range(N)):  # axial pitches from the 1D model, rescaled to the available length
            w = np.array([float(tab[i]["ax"]) for i in range(N)])
            pit = list(sum(pit) * w / w.sum())
    out, a = [], a_in
    for i in range(N):
        out.append(dict(a=a, p=pit[i], r_hub=rh[i], r_tip=rh[i] + hh[i], r_mean=rh[i] + hh[i] / 2, h=hh[i], swirl=swirl[i]))
        a += pit[i]
    return out


def smoothstep(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------
# Turbine units: HP and LP (rotor, stator rows, inner and outer casings, cut open toward the south)
# ---------------------------------------------------------------------------
def cut_params():
    tilt = Q("cut_tilt_deg", 25.0, "cut plane through the shaft axis, tilted this much (deg) above the horizontal toward the south")
    phi_n = math.radians(90.0 + tilt)  # normal of the removed half, measured from +y toward +z
    return phi_n


def keep_vane(phi, phi_n):
    """Stator vanes exist only on the kept side of the cut plane."""
    return math.cos(phi - phi_n) < 0.05


def cutter(name, lay, extent=220.0):
    phi_n = cut_params()
    n = V3((0, math.cos(phi_n), math.sin(phi_n)))
    return L3.tilted_halfspace_cut(name, V3((lay.bx, lay.ax_y, lay.shaft_z)), n, reach=extent)


def kept_range():
    phi_n = cut_params()
    return phi_n + math.pi / 2, phi_n + 3 * math.pi / 2


def finish_cut_object(ob, mats, lay, bevel=0.01):
    cut = cutter("cutter_" + ob.name, lay)
    L3.apply_bool(ob, [cut])
    L3.finish_mesh(ob, mats, cuts=[cut], bevel=bevel)
    put(ob, MOD, "interior")
    bpy.data.objects.remove(cut.obj, do_unlink=True)
    return ob


def offset_ring(outer, t):
    """Closed ring polygon (a, r): the outer contour plus the same contour shifted inward by t (mitered corners)."""
    P = np.asarray(outer, float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6])
    P = P[keep]
    seg = np.diff(P, axis=0)
    seg /= np.linalg.norm(seg, axis=1, keepdims=True)
    nseg = np.stack([-seg[:, 1], seg[:, 0]], axis=1)  # outward normal of each segment
    inner = np.zeros_like(P)
    for i in range(len(P)):
        if i == 0:
            off = nseg[0]
        elif i == len(P) - 1:
            off = nseg[-1]
        else:
            n1, n2 = nseg[i - 1], nseg[i]
            off = (n1 + n2) / (1 + float(n1 @ n2))
        inner[i] = P[i] - off * t
    return np.concatenate([P, inner[::-1]], axis=0)


def drift_solve(rows, g):
    """Rotor exit angle (mean) giving zero net tangential drift per stage, other angles fixed."""
    sin_, sout, rin, rout0 = rows

    def drift(rout):
        T = lambda a, b: float(camber_t(1.0, a, b))  # noqa: E731
        return (T(sin_, sout) + 0.5 * g * (math.tan(sout) + math.tan(rin)) +
                T(rin, rout) + 0.5 * g * (math.tan(rout) + math.tan(sin_)))

    lo, hi = math.radians(-86), math.radians(-20)
    flo, fhi = drift(lo), drift(hi)
    if flo * fhi > 0:
        return lo if abs(flo) < abs(fhi) else hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = drift(mid)
        if fm * flo > 0:
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_unit(kind, name, xc, mats, lay, with_path=True):
    """HP ('hp') or one LP ('lp'). Returns dict(path=[(x,y,z)...], exit_tangent, a_end, r_exit, rotor_obj)."""
    st = stage_geometry(kind)
    N = len(st)
    phi_n = cut_params()
    phi_p = math.radians(Q("path_azimuth_deg", 208.0, "azimuth (deg from +y toward +z) of the followed passage"))
    lp = kind == "lp"
    half = (lay.lp_len if lp else lay.hp_len) / 2
    a_in = st[0]["a"]
    # ---- per stage blade rows and the path (flow toward +x, sign +1) ----
    path = []  # (a, phi, r)
    rows_by_flow = {+1: [], -1: []}
    phi_cur = phi_p
    gap_frac, row_frac = 0.18, 0.32
    for i, s in enumerate(st):
        t = i / max(N - 1, 1)
        p = s["p"]
        cx, g = row_frac * p, gap_frac * p
        r_h, r_t, r_m = s["r_hub"], s["r_tip"], s["r_mean"]
        tw = (lambda a, b, e: a + (b - a) * t ** e)  # noqa: E731
        sin_, sout = math.radians(4 + 6 * t), math.radians(s['swirl'] if s.get('swirl') else 64 + (10 if lp else 3) * t)
        rin = math.radians(-36 - 4 * t)
        nxt_sin = math.radians(4 + 6 * min((i + 1) / max(N - 1, 1), 1.0))
        rout = drift_solve((sin_, sout, rin, math.radians(-62)), g)
        tw_s = -(tw(5, 32 if lp else 6, 2.0))
        tw_ri = -(tw(6, 52 if lp else 6, 2.2))
        tw_ro = -(tw(6, 30 if lp else 6, 2.0))
        taper = (1.0 + 0.15 * t * (1 if lp else 0), 1.0 - 0.28 * t * (1 if lp else 0))
        nsp = 3 if not lp else (3 if t < 0.5 else 5 if t < 0.85 else 7)
        # stator
        a_s, a_r = s["a"], s["a"] + cx + g
        n_s = max(24, int(round(2 * math.pi * r_m / (0.55 * cx * (1.0)))))
        n_r = max(24, int(round(2 * math.pi * r_m / (0.5 * cx))))
        pitch_s, pitch_r = 2 * math.pi / n_s, 2 * math.pi / n_r
        # path through the stator
        phi0_s = phi_cur
        ts = lambda xi: camber_t(xi, sin_, sout) * cx / r_m  # noqa: E731
        for xi in np.linspace(0, 1, 9):
            path.append((a_s + xi * cx, phi0_s + float(ts(xi)), r_m))
        phi_e = phi0_s + float(ts(1.0))
        # gap 1: quadratic S(x)
        m0, m1 = math.tan(sout), math.tan(rin)
        for u in np.linspace(0, 1, 6)[1:]:
            path.append((a_s + cx + u * g, phi_e + g * (m0 * u + (m1 - m0) * u * u / 2) / r_m, r_m))
        phi_r0 = phi_e + g * 0.5 * (m0 + m1) / r_m
        tr = lambda xi: camber_t(xi, rin, rout) * cx / r_m  # noqa: E731
        for xi in np.linspace(0, 1, 9)[1:]:
            path.append((a_r + xi * cx, phi_r0 + float(tr(xi)), r_m))
        phi_e2 = phi_r0 + float(tr(1.0))
        m0, m1 = math.tan(rout), math.tan(nxt_sin)
        r_next = st[i + 1]["r_mean"] if i + 1 < N else r_m
        phi_cur = phi_e2 + g * 0.5 * (m0 + m1) / r_m
        for u in np.linspace(0, 1, 6)[1:]:
            rr = r_m + (r_next - r_m) * smoothstep(u)
            path.append((a_r + cx + u * g, phi_e2 + g * (m0 * u + (m1 - m0) * u * u / 2) / r_m, rr))
        for sgn in (+1, -1):
            kw = dict(sign=sgn)
            stator = Row("stator", a_s, cx, r_h, r_t + 0.012, math.degrees(sin_), math.degrees(sout), tw_s * 0.5, tw_s,
                         taper, 0.16, n_s, phi0_s - pitch_s / 2, n_span=nsp, **kw)
            rotor = Row("rotor", a_r, cx, r_h, r_t, math.degrees(rin), math.degrees(rout), tw_ri, tw_ro, taper, 0.15, n_r,
                        phi_r0 - pitch_r / 2, n_span=nsp, **kw)
            rows_by_flow[sgn].append((stator, rotor, s))
    return dict(st=st, rows=rows_by_flow, path=path, phi_n=phi_n, half=half, lp=lp, row_frac=row_frac, gap_frac=gap_frac)


def drum_profile(U, journal_r=None):
    """Rotor body profile [(a, r)] from the left coupling to the right one (axis coordinate relative to the unit center)."""
    st, lp, half = U["st"], U["lp"], U["half"]
    rf, gf = U["row_frac"], U["gap_frac"]
    r_j = journal_r or (0.62 if lp else 0.42)

    def side():
        pts = [(0.0, st[0]["r_hub"] + 0.12)]
        for s in st:
            cxr = rf * s["p"]
            a_s, a_r = s["a"], s["a"] + cxr + gf * s["p"]
            pts += [(a_s - 0.02, s["r_hub"] - 0.05), (a_r - 0.05, s["r_hub"] - 0.05), (a_r - 0.05, s["r_hub"]),
                    (a_r + cxr + 0.05, s["r_hub"]), (a_r + cxr + 0.05, s["r_hub"] - 0.05)]
        a_last = st[-1]["a"] + st[-1]["p"]
        pts += [(a_last + 0.15, st[-1]["r_hub"] - 0.12), (a_last + 0.5, r_j * 1.25), (half - 0.25, r_j * 1.2), (half - 0.2, r_j)]
        return pts
    right = side()
    left = [(-a, r) for a, r in right][::-1]
    return left + right[1:]


def build_rotor(U, xc, lay, a_left, a_right):
    """Rotor mesh builder (world coordinates): drum, rotor blade rows of both flows, tip shrouds, journals and flanges."""
    mb = MB()
    for sgn in (+1, -1):
        for stator, rotor, s in U["rows"][sgn]:
            add_row(mb, rotor, xc, lay, 1)
    lp = U["lp"]
    r_fl = 0.95 if lp else 0.72
    r_j = 0.5 if lp else 0.38
    body = [(a, r) for a, r in drum_profile(U)]
    full = [(a_left, 0.0), (a_left, r_fl), (a_left + 0.16, r_fl), (a_left + 0.16, r_j), (body[0][0] - 0.2, r_j)] + body + \
           [(body[-1][0] + 0.2, r_j), (a_right - 0.16, r_j), (a_right - 0.16, r_fl), (a_right, r_fl), (a_right, 0.0)]
    mb_revolve(mb, full, (xc, lay.ax_y, lay.shaft_z), (1, 0, 0), 0, 96)
    # coupling bolts
    for a_f, sg in ((a_left + 0.16, 1), (a_right - 0.16, -1)):
        for k in range(14):
            t = 2 * math.pi * k / 14
            c = np.array([xc + a_f, lay.ax_y + (r_fl - 0.13) * math.cos(t), lay.shaft_z + (r_fl - 0.13) * math.sin(t)])
            mb_cyl(mb, c, c + np.array([sg * 0.05, 0, 0]), 0.05, 0, 8)
    if lp:  # lacing wire of the long last stage blades
        for sgn in (+1, -1):
            stator, rotor, s = U["rows"][sgn][-1]
            rw = rotor.r_hub + 0.62 * (rotor.r_tip - rotor.r_hub)
            mb_torus(mb, (xc + sgn * (rotor.a0 + 0.5 * rotor.cx), lay.ax_y, lay.shaft_z), rw, 0.014, 1, 96)
    return mb


def mb_torus(mb, c, R, r, mat=0, seg=64, minor=6):
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    u = np.linspace(0, 2 * np.pi, minor, endpoint=False)
    P = np.zeros((seg, minor, 3))
    for k, tt in enumerate(t):
        ctr = np.array([c[0], c[1] + R * math.cos(tt), c[2] + R * math.sin(tt)])
        rad = np.array([0, math.cos(tt), math.sin(tt)])
        ax = np.array([1.0, 0, 0])
        P[k] = ctr + (np.cos(u)[:, None] * rad + np.sin(u)[:, None] * ax) * r
    V, F = surf(P)
    mb.add(V, F, mat)


def build_stators(name, U, xc, lay, mats):
    mb = MB()
    n_tri = 0
    phi_n = U["phi_n"]
    for sgn in (+1, -1):
        for stator, rotor, s in U["rows"][sgn]:
            n_tri += add_row(mb, stator, xc, lay, 0, keep=lambda ph: keep_vane(ph + 0.0, phi_n))
    return mb, n_tri


def staircase_inner(U, extra=0.012):
    """Inner contour [(a, r)] of the inner casing, flow 0..+a (stepped on the rotor tip radii)."""
    st = U["st"]
    r_ch = st[0]["r_tip"] + 0.55
    right = [(0.0, r_ch), (st[0]["a"] - 0.05, r_ch), (st[0]["a"] - 0.05, st[0]["r_tip"] + extra)]
    for i, s in enumerate(st):
        right.append((s["a"] - 0.03, s["r_tip"] + extra))
        right.append((s["a"] + s["p"] - 0.03, s["r_tip"] + extra))
        if i + 1 < len(st):
            right.append((s["a"] + s["p"] - 0.03, st[i + 1]["r_tip"] + extra))
    return right


def inner_casing(mb, U, xc, lay, thick=0.26, flare=None):
    right = staircase_inner(U)
    if flare:
        right = right + flare
    inner = [(-a, r) for a, r in right[::-1]] + right[1:]
    a0, a1 = kept_range()
    mb_revolve_poly(mb, offset_ring(inner, -thick), xc, lay, a0, a1, 0, 1, 160)


def hp_casings(U, xc, lay, mats):
    half, ro = U["half"], lay.hp_ro
    outer = [(-half - 0.6, 1.05), (-half - 0.6, 1.5), (-half - 0.05, 1.95), (-half, ro - 0.2), (-half + 0.15, ro),
             (half - 0.15, ro), (half, ro - 0.2), (half + 0.05, 1.95), (half + 0.6, 1.5), (half + 0.6, 1.05)]
    mb = MB()
    a0, a1 = kept_range()
    mb_revolve_poly(mb, offset_ring(outer, 0.32), xc, lay, a0, a1, 0, 1, 160)
    inner_casing(mb, U, xc, lay)
    mb.finish("hp_casing", [mats["casing"], mats["cut"]], part="interior", sharp=35, bevel=0.01)


def prism_x(name, poly_yz, x0, x1):
    """Convex (y, z) polygon extruded along x between x0 and x1."""
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for y, z in poly_yz]
    b = [bm.verts.new((x1, y, z)) for y, z in poly_yz]
    bm.faces.new(a[::-1])
    bm.faces.new(b)
    n = len(a)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i]))
    return L3.obj_from_bm(name, bm)


def lp_casings(U, xc, lay, mats):
    half, zs, zf = U["half"], lay.shaft_z, lay.flange_z
    w = lay.lp_wid / 2
    up = lay.lp_up
    cy = lay.ax_y
    t = 0.22
    poly = [(-w, zf), (w, zf), (w, zs + 1.1), (w - 0.9, zs + up - 1.1), (w - 2.0, zs + up), (-w + 2.0, zs + up),
            (-w + 0.9, zs + up - 1.1), (-w, zs + 1.1)]
    inner_poly = [(-w + t, zf - 1), (w - t, zf - 1), (w - t, zs + 1.1), (w - 0.9 - t * 0.6, zs + up - 1.1 - t * 0.5),
                  (w - 2.0 - t * 0.4, zs + up - t), (-w + 2.0 + t * 0.4, zs + up - t), (-w + 0.9 + t * 0.6, zs + up - 1.1 - t * 0.5),
                  (-w + t, zs + 1.1)]
    outer = prism_x("lp_outer_casing", [(y + cy, z) for y, z in poly], xc - half, xc + half)
    hollow = prism_x("lp_hollow", [(y + cy, z) for y, z in inner_poly], xc - half + t, xc + half - t)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=1.05, radius2=1.05, depth=2 * half + 2)
    bore = L3.obj_from_bm("lp_bore", bm)
    bore.rotation_euler = (0, math.pi / 2, 0)
    bore.location = (xc, cy, zs)
    bpy.context.view_layer.update()
    L3.apply_bool(outer, [hollow, bore])
    bpy.data.objects.remove(hollow, do_unlink=True)
    bpy.data.objects.remove(bore, do_unlink=True)
    finish_cut_object(outer, [mats["casing"], mats["cut"]], lay, bevel=0.012)
    # inner casing with the exhaust flow guide
    st = U["st"]
    a_end = st[-1]["a"] + st[-1]["p"]
    r_l = st[-1]["r_tip"] + 0.012
    flare = [(a_end + 0.15, r_l + 0.05), (a_end + 0.35, r_l + 0.30), (a_end + 0.55, r_l + 0.75), (half - 0.45, r_l + 1.35)]
    mb = MB()
    inner_casing(mb, U, xc, lay, flare=flare)
    a0, a1 = kept_range()
    for sg in (1, -1):  # bearing cones
        ring = offset_ring([(sg * (half - 0.55), 0.95), (sg * (half - 0.55), 1.35), (sg * (half - 0.9), 1.9)], 0.18)
        mb_revolve_poly(mb, ring, xc, lay, a0, a1, 0, 1, 64)
    mb.finish("lp_inner_casing", [mats["casing"], mats["cut"]], part="interior", sharp=35, bevel=0.01)


# ---------------------------------------------------------------------------
# The turbine generator train
# ---------------------------------------------------------------------------
def machine_extents(lay):
    ext = {}
    for k in lay.order:
        if k == "hp":
            h = lay.hp_len / 2
        elif k.startswith("lp"):
            h = lay.lp_len / 2
        elif k == "generator":
            h = lay.gen_len / 2
        else:
            h = lay.exc_len / 2
        ext[k] = (lay.xc[k] - h, lay.xc[k] + h)
    return ext


def rotor_ends(lay, ext):
    out = {}
    for i, k in enumerate(lay.order):
        x0, x1 = ext[k]
        left = (ext[lay.order[i - 1]][1] + x0) / 2 + 0.06 if i > 0 else x0 - 1.8
        right = (x1 + ext[lay.order[i + 1]][0]) / 2 - 0.06 if i + 1 < len(lay.order) else x1 + 1.2
        out[k] = (left - lay.xc[k], right - lay.xc[k])
    return out


def emit_turbine(k, xc, lay, mats, ends, units):
    kind = "hp" if k == "hp" else "lp"
    U = build_unit(kind, k, xc, mats, lay)
    units[k] = U
    if kind == "hp":
        hp_casings(U, xc, lay, mats)
    else:
        lp_casings(U, xc, lay, mats)
    rmb = build_rotor(U, xc, lay, *ends)
    ob = rmb.finish("rotor_" + k, [mats["rotor"], mats["blade"]], part="rotor", origin=(xc, lay.ax_y, lay.shaft_z), sharp=45)
    smb, n = build_stators(k, U, xc, lay, mats)
    if not smb.empty():
        smb.finish("stator_vanes_" + k, [mats["blade"]], part="interior", sharp=45)
    return U


def emit_generator(k, xc, lay, mats, ends):
    """Generator (k='generator') or exciter: stator frame cut open toward the south, rotor with end windings."""
    gen = k == "generator"
    L = lay.gen_len if gen else lay.exc_len
    R = lay.gen_d / 2 if gen else lay.exc_d / 2
    h = L / 2
    a0, a1 = kept_range()
    mb = MB()
    frame = [(-h, R * 0.55), (-h, R - 0.12), (-h + 0.18, R), (h - 0.18, R), (h, R - 0.12), (h, R * 0.55)]
    mb_revolve_poly(mb, offset_ring(frame, 0.16), xc, lay, a0, a1, 0, 1, 128)
    r_core_in, r_core_out = R * 0.60, R * 0.88
    core_h = h - 0.9 if gen else h - 0.35
    mb_revolve_poly(mb, [(-core_h, r_core_in), (-core_h, r_core_out), (core_h, r_core_out), (core_h, r_core_in)], xc, lay, a0, a1, 3, 1, 128)
    # end windings
    for sg in (1, -1):
        w = [(sg * core_h, r_core_in + 0.05), (sg * core_h, r_core_in + 0.45), (sg * (core_h + (0.75 if gen else 0.3)), r_core_in + 0.3),
             (sg * (core_h + (0.75 if gen else 0.3)), r_core_in + 0.05)]
        mb_revolve_poly(mb, w, xc, lay, a0, a1, 2, 1, 96)
    # outer stiffening rings
    n_rb = int(L // 1.4)
    for i in range(n_rb + 1):
        xr = -h + 0.4 + (L - 0.8) * i / max(n_rb, 1)
        mb_revolve_poly(mb, [(xr - 0.1, R - 0.02), (xr - 0.1, R + 0.1), (xr + 0.1, R + 0.1), (xr + 0.1, R - 0.02)], xc, lay, a0, a1, 0, 1, 96)
    ob = mb.finish(k + "_stator_frame", [mats["gen_paint"], mats["cut"], mats["brass"], mats["lagging"]], part="interior", sharp=35)
    # terminal box with bushings under the generator (kept side)
    tb = MB()
    if gen:
        mb_box(tb, (xc - 3.0, lay.ax_y + 0.0, lay.shaft_z - R - 0.7), (3.4, 2.4, 1.5), 0)
        for j in range(3):
            mb_cyl(tb, (xc - 3.9 + 0.9 * j, lay.ax_y, lay.shaft_z - R - 1.45), (xc - 3.9 + 0.9 * j, lay.ax_y, lay.shaft_z - R - 2.5), 0.2, 1, 16)
        tb.finish("generator_terminal_box", [mats["gen_paint"], mats["brass"]], part="interior", sharp=35)
    # rotor
    rb = MB()
    r_body = R * 0.52
    body_h = core_h + 0.3
    ra = 0.5 if gen else 0.36
    r_fl = 0.8 if gen else 0.62
    a_l, a_r = ends
    prof = [(a_l, 0.0), (a_l, r_fl), (a_l + 0.16, r_fl), (a_l + 0.16, ra), (-h + 0.3, ra), (-body_h - 0.8, ra * 1.4),
            (-body_h - 0.8, r_body * 0.9), (-body_h, r_body * 0.9), (-body_h, r_body), (body_h, r_body), (body_h, r_body * 0.9),
            (body_h + 0.8, r_body * 0.9), (body_h + 0.8, ra * 1.4), (h - 0.3, ra), (a_r - 0.16, ra), (a_r - 0.16, r_fl), (a_r, r_fl), (a_r, 0.0)]
    mb_revolve(rb, prof, (xc, lay.ax_y, lay.shaft_z), (1, 0, 0), 0, 96)
    # rotor body slots (dark grooves) and collector rings for the exciter
    for j in range(24):
        t = 2 * math.pi * j / 24
        for sg in (1,):
            p0 = np.array([xc - body_h, lay.ax_y + (r_body + 0.001) * math.cos(t), lay.shaft_z + (r_body + 0.001) * math.sin(t)])
            p1 = p0 + np.array([2 * body_h, 0, 0])
            mb_cyl(rb, p0, p1, 0.035, 1, 4, caps=False)
    for a_f, sgn in ((a_l + 0.16, 1), (a_r - 0.16, -1)):
        for j in range(14):
            t = 2 * math.pi * j / 14
            c = np.array([xc + a_f, lay.ax_y + (r_fl - 0.12) * math.cos(t), lay.shaft_z + (r_fl - 0.12) * math.sin(t)])
            mb_cyl(rb, c, c + np.array([sgn * 0.05, 0, 0]), 0.045, 0, 8)
    rb.finish("rotor_" + k, [mats["rotor"], mats["steel_dark"]], part="rotor", origin=(xc, lay.ax_y, lay.shaft_z), sharp=45)


def emit_bearings(lay, mats, ext, ends_by):
    """Bearing housings in the gaps between machines and on the outer ends."""
    mb = MB()
    order = lay.order
    xs = []
    for i, k in enumerate(order):
        x0, x1 = ext[k]
        if i == 0:
            xs.append(x0 - 1.1)
        if i + 1 < len(order):
            xn = ext[order[i + 1]][0]
            xs += [x1 + 1.3, xn - 1.3] if xn - x1 > 3.6 else [(x1 + xn) / 2]
        else:
            xs.append(x1 + 0.9)
    for x in xs:
        z0 = lay.shaft_z - 1.15
        mb_box(mb, (x, lay.ax_y, z0 - 0.35), (1.7, 2.0, 1.4), 0)
        mb_box(mb, (x, lay.ax_y, lay.shaft_z + 0.62), (1.5, 1.7, 0.45), 0)
        mb_cyl(mb, (x, lay.ax_y - 1.0, lay.shaft_z + 0.2), (x, lay.ax_y - 1.6, lay.shaft_z + 0.2), 0.18, 1, 12)
    mb.finish("bearing_housings", [mats["casing"], mats["steel_clad"]], part="interior", sharp=35, bevel=0.02)


def emit_pedestal(lay, mats, ext):
    """Turbine pedestal: pit floor and walls, columns, transverse and longitudinal beams, generator block."""
    mb = MB()
    zb = lay.hotwell_bottom - 1.0
    x0, x1 = lay.pit_x0, lay.pit_x1
    hw = lay.pit_hw
    cy = lay.ax_y
    # pit floor and walls
    mb_box(mb, ((x0 + x1) / 2, cy, zb - 0.5), (x1 - x0 + 2, 2 * hw + 2, 1.0), 0)
    wall_z0, wall_z1 = zb, lay.grade
    for sy in (-1, 1):
        mb_box(mb, ((x0 + x1) / 2, cy + sy * (hw + 0.5), (wall_z0 + wall_z1) / 2), (x1 - x0 + 2, 1.0, wall_z1 - wall_z0), 0)
    for sx in (-1, 1):
        xe = x0 - 0.5 if sx < 0 else x1 + 0.5
        mb_box(mb, (xe, cy, (wall_z0 + wall_z1) / 2), (1.0, 2 * hw, wall_z1 - wall_z0), 0)
    # beams
    z_top = lay.deck
    xa, xb = ext[lay.order[0]][0] - 1.5, ext[lay.order[-1]][1] + 1.5
    for sy in (-1, 1):  # side beams under every machine but the LPs, which sit on their condensers
        segs_b = []
        for i, k in enumerate(lay.order):
            if k.startswith("lp"):
                continue
            a_ = ext[k][0] - 1.5 if i == 0 else (ext[lay.order[i - 1]][1] + ext[k][0]) / 2
            b_ = ext[k][1] + 1.5 if i + 1 == len(lay.order) else (ext[k][1] + ext[lay.order[i + 1]][0]) / 2
            segs_b.append((a_, b_))
        for a_, b_ in segs_b:
            mb_box(mb, ((a_ + b_) / 2, cy + sy * 5.6, z_top - 1.1), (b_ - a_, 1.8, 2.2), 0)
    gaps = []
    for i in range(len(lay.order) - 1):
        a, b = ext[lay.order[i]][1], ext[lay.order[i + 1]][0]
        gaps.append((a + b) / 2)
    gaps = [xa + 0.9] + gaps + [xb - 0.9]
    x_sup = (lay.xc[lay.lps[-2]] + lay.xc[lay.lps[-1]]) / 2 if len(lay.lps) > 1 else None
    for xg in gaps:
        mb_box(mb, (xg, cy, z_top - 1.1), (1.8, 11.4, 2.2), 0)
        split = x_sup is not None and abs(xg - x_sup) < 1.0
        for sy in (-1, 1):
            for dx in ((-2.45, 2.45) if split else (0.0,)):
                mb_box(mb, (xg + dx, cy + sy * 5.6, (z_top - 2.2 + zb) / 2), (1.8, 1.8, z_top - 2.2 - zb), 0)
        if split:
            for sy in (-1, 1):
                mb_box(mb, (xg, cy + sy * 5.6, z_top - 2.5), (6.9, 1.8, 0.8), 0)
    # generator and exciter block
    for k in ("generator", "exciter"):
        if k in ext:
            xa_, xb_ = ext[k]
            hgt = lay.shaft_z - (lay.gen_d / 2 if k == "generator" else lay.exc_d / 2) - 0.2 - zb
            mb_box(mb, ((xa_ + xb_) / 2, cy, zb + hgt / 2), (xb_ - xa_ - 0.6, 6.4, hgt), 0)
    mb.finish("turbine_pedestal", [mats["concrete"]], part="interior", sharp=35, bevel=0.04)


# ---------------------------------------------------------------------------
# Instancing (geometry nodes), small equipment builders
# ---------------------------------------------------------------------------
def instance_points(name, pts, template, module=MOD, part="interior"):
    """One object that instances `template` (an object, hidden) at every point of `pts` (N, 3) with geometry nodes."""
    pts = np.asarray(pts, float)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", pts.ravel().astype(np.float32))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ng = bpy.data.node_groups.new(name + "_nodes", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = template
    oi.inputs["As Instance"].default_value = True
    try:
        oi.transform_space = "RELATIVE"
    except Exception:  # noqa: BLE001
        pass
    ng.links.new(gi.outputs[0], iop.inputs["Points"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(iop.outputs["Instances"], go.inputs[0])
    md = ob.modifiers.new("inst", "NODES")
    md.node_group = ng
    template.hide_render = True
    template.hide_viewport = True
    put(ob, module, part)
    return ob


def template_mesh(name, mb, mats):
    ob = mb.finish(name, mats, part="detail", sharp=60)
    return ob


def hvessel(mb, x0, x1, y, z, R, mat=0, dome=None, sides=40, saddle_mat=None):
    """Horizontal vessel along x with elliptical heads and two saddles."""
    dome = dome if dome is not None else R * 0.5
    t = np.linspace(0, math.pi / 2, 9)
    left = [(x0 - dome * math.sin(a), R * math.cos(a)) for a in t[::-1]]
    right = [(x1 + dome * math.sin(a), R * math.cos(a)) for a in t]
    prof = [(x0 - dome, 0.0)] + [(a, r) for a, r in left[1:]] + [(x1, R)] + [(a, r) for a, r in right[1:]]
    prof = [(x0 - dome, 0.0)] + [(a, r) for a, r in left[1:]] + [(x1 + dome * math.sin(a), R * math.cos(a)) for a in t[::1]]
    mb_revolve(mb, [(a, r) for a, r in prof], (0, y, z), (1, 0, 0), mat, sides)
    for xs in (x0 + (x1 - x0) * 0.2, x0 + (x1 - x0) * 0.8):
        mb_box(mb, (xs, y, z - R - 0.35), (0.7, R * 1.5, 0.7), saddle_mat if saddle_mat is not None else mat)


def vcan_pump(mb, x, y, z0, mats_idx, can_h=6.0, can_r=0.6, motor_h=2.4):
    mb_cyl(mb, (x, y, z0), (x, y, z0 + can_h), can_r, mats_idx[0], 28)
    mb_cyl(mb, (x, y, z0 + can_h), (x, y, z0 + can_h + 0.5), can_r * 1.3, mats_idx[0], 28)
    mb_box(mb, (x + can_r * 1.6, y, z0 + can_h + 0.3), (can_r * 2.2, can_r * 0.9, can_r * 0.9), mats_idx[0])
    mb_cyl(mb, (x, y, z0 + can_h + 0.5), (x, y, z0 + can_h + 0.5 + motor_h), can_r * 0.95, mats_idx[1], 28)
    for k in range(9):  # cooling fins
        zf = z0 + can_h + 0.8 + k * (motor_h - 0.5) / 8
        mb_cyl(mb, (x, y, zf), (x, y, zf + 0.06), can_r * 1.08, mats_idx[1], 28)
    mb_cyl(mb, (x, y, z0 + can_h + 0.5 + motor_h), (x, y, z0 + can_h + 0.5 + motor_h + 0.35), can_r * 0.55, mats_idx[1], 20)


# ---------------------------------------------------------------------------
# MSRs, valves, crossunder / crossover pipes
# ---------------------------------------------------------------------------
def msr_layout(lay):
    n = lay.msr_n
    n_s = (n + 1) // 2
    lp_x = [lay.xc[k] for k in lay.lps]
    mid = 0.5 * (min(lp_x) + max(lp_x))
    gap = Q("msr_gap", 1.4, "gap between two MSRs on the same side (m)")
    out = []
    for side, cnt in ((-1, n_s), (+1, n - n_s)):
        total = cnt * lay.msr_len + max(cnt - 1, 0) * gap
        x_start = mid - total / 2
        for j in range(cnt):
            xcn = x_start + (j + 0.5) * lay.msr_len + j * gap
            out.append(dict(side=side, j=j, xc=xcn, y=lay.ax_y + side * lay.msr_y, z=lay.msr_z,
                            x0=xcn - lay.msr_len / 2, x1=xcn + lay.msr_len / 2))
    return out


def mirror_y(lay, p, side):
    """Point p expressed for the south side (side = -1) -> mirrored to the north side when side = +1."""
    p = list(p)
    if side > 0:
        p[1] = 2 * lay.ax_y - p[1]
    return p


def hp_exhaust_ends(lay):
    xc = lay.xc["hp"]
    return {"east": xc + 4.3, "west": xc - 4.3}


def msr_nozzle(lay, m, kind):
    """(surface point, outer point, unit direction) of the MSR inlet or outlet nozzle at the angle kept by the cut."""
    if kind == "in":
        phi = math.radians(340.0 if m["side"] < 0 else 218.0)
    else:
        phi = math.radians(20.0)
    R = lay.msr_d / 2 + 0.05
    d = np.array([0.0, math.cos(phi), math.sin(phi)])
    c = np.array([0.0, m["y"], m["z"]])
    return c + d * R, c + d * (R + 1.5), d


def msr_x_in(m, i):
    return m["x0"] + 3.2 + 3.0 * i + 0.035  # centre of a chevron gap (plate pitch 0.07, first plate at x0 + 0.4)


def crossunder_route(lay, m, end, i, st_hp):
    """Cold reheat pipe i (0, 1) from the HP exhaust nozzle to the inlet nozzle of MSR m. Returns the polyline."""
    xc = lay.xc["hp"]
    sg = 1 if end == "east" else -1
    xe = xc + sg * 4.3
    xp = xe + sg * 1.5 * i
    r_in = st_hp[-1]["r_tip"] + 0.35
    ay, sz = lay.ax_y, lay.shaft_z
    side = m["side"]
    phi = math.radians(228 + 14 * i)
    if side > 0:
        phi = 2 * math.pi - phi
    inner = (xe, ay + r_in * math.cos(phi), sz + r_in * math.sin(phi))
    out = (xe, ay + 3.4 * math.cos(phi), sz + 3.4 * math.sin(phi))
    zlev = 14.4 + 3.0 * (m["j"] % 2)
    x_in = msr_x_in(m, i)
    ns, no, d = msr_nozzle(lay, m, "in")
    y_s = lambda v: ay + side * (ay - v)  # noqa: E731  south-coordinate -> side coordinate
    pts = [inner, out, (xp, y_s(ay - 5.0), 9.4 - 0.35 * i), (xp, y_s(ay - 9.6), 9.4 - 0.35 * i), (xp, y_s(ay - 9.6), zlev),
           (xp, y_s(ay - 12.0), zlev), (x_in, y_s(ay - 12.0), zlev), (x_in, no[1], no[2]), (x_in, ns[1], ns[2])]
    return pts


def vbody(mb, p, axis, r, length, mat):
    p = np.asarray(p, float)
    a = np.asarray(axis, float)
    mb_cyl(mb, p - a * length / 2, p + a * length / 2, r, mat, 24)


def emit_msr(lay, mats):
    """MSR shells (cut open), supports, chevron separators, reheater tubes, nozzles. Returns the MSR descriptors."""
    msrs = msr_layout(lay)
    a0, a1 = kept_range()
    R = lay.msr_d / 2
    shell_mb, int_mb, plate_mb, noz_mb = MB(), MB(), MB(), MB()
    tube_pts = []
    pitch_t = Q("msr_tube_pitch", 0.032, "MSR reheater tube pitch (m), estimate")
    tube_od = Q("msr_tube_od", 0.019, "MSR reheater tube OD (m), estimate")
    plate_pitch = 0.07
    for m in msrs:
        L, h = lay.msr_len, lay.msr_len / 2
        t = np.linspace(0, math.pi / 2, 7)
        dome = R * 0.45
        contour = [(-h - dome * math.sin(a), R * math.cos(a) + 0.02) for a in t[::-1]] + \
                  [(h + dome * math.sin(a), R * math.cos(a) + 0.02) for a in t]
        contour[0] = (contour[0][0], 0.04)
        contour[-1] = (contour[-1][0], 0.04)
        yz = (m["y"], m["z"])
        mb_revolve_poly(shell_mb, offset_ring(contour, 0.045), m["xc"], lay, a0, a1, 0, 1, 96, yz=yz)
        for kk in range(1, 14):
            xr = -h + L * kk / 14
            mb_revolve_poly(shell_mb, [(xr - 0.07, R - 0.02), (xr - 0.07, R + 0.1), (xr + 0.07, R + 0.1), (xr + 0.07, R - 0.02)],
                            m["xc"], lay, a0, a1, 0, 1, 64, yz=yz)
        for xs in (-h * 0.55, h * 0.55):
            mb_box(int_mb, (m["xc"] + xs, m["y"], (lay.deck + m["z"] - R) / 2), (1.0, 2.6, m["z"] - R - lay.deck), 0)
        mb_cyl(int_mb, (m["xc"] - h * 0.3, m["y"] - m["side"] * 0.0, lay.deck + 0.2), (m["xc"] - h * 0.3, m["y"], m["z"] - R + 0.3), 0.45, 0, 20)
        # nozzles
        for kind, xs in (("in", [msr_x_in(m, 0), msr_x_in(m, 1)]), ("out", None)):
            ns, no, d = msr_nozzle(lay, m, kind)
            if kind == "out":
                continue
            for xv in xs:
                mb_cyl(noz_mb, (xv, *(ns[1:] - d[1:] * 0.15)), (xv, *no[1:]), 0.42, 0, 24)
                mb_cyl(noz_mb, (xv, *(no[1:] - d[1:] * 0.1)), (xv, *(no[1:] + d[1:] * 0.1)), 0.56, 0, 24)
        # chevron separator banks (vertical zigzag plates, kept side only)
        npl = int((L - 1.0) / plate_pitch)
        for yb in (-1.30, 1.30):
            zt = min(0.46 * yb, 1.1)
            if zt < -1.15:
                continue
            ys = m["y"] + yb + np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
            xs_ = m["xc"] - h + 0.4 + plate_pitch * np.arange(npl)
            zz = np.array([m["z"] - 1.15, m["z"] + zt])
            for xp in xs_:
                xz = xp + np.array([0.0, 0.014, 0.0, 0.014, 0.0])
                P = np.zeros((2, 5, 3))
                P[:, :, 0] = xz
                P[:, :, 1] = ys
                P[0, :, 2], P[1, :, 2] = zz[0], zz[1]
                V, F = surf(P, closed_v=False)
                plate_mb.add(V, F, 0)
                plate_mb.add(V, F[:, ::-1], 0)
        # reheater tubes: square lattice, lane at y_rel = 0
        ny, nz = 22, 16
        for iy in range(ny):
            for iz in range(nz):
                yr = (iy - (ny - 1) / 2) * pitch_t
                zr = -0.1 + iz * pitch_t
                if abs(yr) > 0.78 or zr > 0.46 * yr - 0.02:
                    continue
                tube_pts.append((m["xc"], m["y"] + yr, m["z"] + zr))
    shell_mb.finish("msr_shells", [mats["lagging"], mats["cut"]], part="interior", sharp=35)
    int_mb.finish("msr_supports", [mats["casing"]], part="interior", sharp=35, bevel=0.02)
    noz_mb.finish("msr_nozzles", [mats["lagging"]], part="interior", sharp=35)
    plate_mb.finish("msr_chevron_plates", [mats["blade"]], part="interior", smooth=False)
    tm = MB()
    mb_cyl(tm, (-lay.msr_len / 2 + 0.6, 0, 0), (lay.msr_len / 2 - 0.6, 0, 0), tube_od / 2, 0, 6, caps=False)
    tt = template_mesh("msr_tube_template", tm, [mats["copper_tube"]])
    instance_points("msr_reheater_tubes", np.array(tube_pts), tt)
    return msrs


def lp_inlet_point(lay, U, side):
    r_ch = U["st"][0]["r_tip"] + 0.55
    phi = math.radians(100.0 if side < 0 else 80.0)
    return (None, lay.ax_y + r_ch * math.cos(phi), lay.shaft_z + r_ch * math.sin(phi))


def crossover_route(lay, m, xlp, U):
    ns, no, d = msr_nozzle(lay, m, "out")
    x_o = min(max(xlp, m["x0"] + 1.8), m["x1"] - 1.8)
    _, yi, zi = lp_inlet_point(lay, U, m["side"])
    ztop = lay.shaft_z + lay.lp_up + 2.9
    return [(x_o, ns[1], ns[2]), (x_o, no[1], no[2]), (x_o, no[1], ztop), (xlp, no[1], ztop),
            (xlp, yi - 0.0, ztop), (xlp, yi, zi)]


def steam_route(lay, U_hp, side):
    """Main steam lead to the HP inlet (side -1 = the followed south lead)."""
    e = lay.conn["main_steam_entry"]
    ay = lay.ax_y
    xc = lay.xc["hp"]
    ys = (lambda v: v) if side < 0 else (lambda v: 2 * ay - v)  # noqa: E731
    r_ch = U_hp["st"][0]["r_tip"] + 0.55
    phi = math.radians(130.0 if side < 0 else 50.0)
    inlet = (xc, ay + r_ch * math.cos(phi), lay.shaft_z + r_ch * math.sin(phi))
    zv = 14.8
    pts = [(e.x, ys(e.y), e.z), (e.x + 6.0, ys(e.y), e.z), (e.x + 6.0, ys(e.y), zv), (xc - 2.5, ys(e.y), zv),
           (xc, ys(e.y), zv), inlet]
    return pts


def emit_valves(mb, lay, side, zv=14.8):
    e = lay.conn["main_steam_entry"]
    ay = lay.ax_y
    y = e.y if side < 0 else 2 * ay - e.y
    for x, kind in ((e.x + 9.2, "stop"), (e.x + 12.8, "control")):
        c = np.array([x, y, zv])
        mb_cyl(mb, c - [1.05, 0, 0], c + [1.05, 0, 0], 0.62, 0, 28)            # body
        mb_cyl(mb, c, c + [0, 0, 1.55], 0.38, 0, 24)                              # bonnet
        mb_cyl(mb, c + [0, 0, 1.4], c + [0, 0, 3.1], 0.46 if kind == "stop" else 0.4, 1, 24)  # actuator
        mb_cyl(mb, c + [0, 0, 3.1], c + [0, 0, 3.4], 0.28, 1, 20)
        mb_cyl(mb, c + [0, 0.62, 0.0], c + [0, 1.5, 0.0], 0.2, 1, 16)           # hydraulic line stub
        mb_box(mb, c + [0, 0, -1.3], (1.2, 0.9, 1.2), 0)                          # support


def emit_piping(lay, mats, units, msrs):
    """Steam leads, valves, crossunder and crossover pipes. Returns the followed routes."""
    mb = MB()
    r_ms = PL("main_steam.pipe_od") / 2
    routes = {}
    for side in (-1, +1):
        pts = steam_route(lay, units["hp"], side)
        mb_pipe(mb, pts, r_ms + 0.07, 0, bend=1.6)
        emit_valves(mb, lay, side)
        if side < 0:
            routes["steam"] = pts
    # cold reheat: east exhaust feeds MSR j even, west exhaust MSR j odd, 2 pipes each
    r_cu = Q("crossunder_radius", 0.7, "cold reheat pipe radius (m), estimate")
    for m in msrs:
        end = "east" if m["j"] % 2 == 0 else "west"
        for i in range(2):
            pts = crossunder_route(lay, m, end, i, units["hp"]["st"])
            mb_pipe(mb, pts, r_cu, 0, bend=2.2, flange_every=6.0, flange_mat=1)
            if m["side"] < 0 and m["j"] == 0 and i == 0:
                routes["crossunder"] = pts
    r_co = Q("crossover_radius", 1.15, "crossover pipe radius (m), estimate")
    for k in lay.lps:
        xlp = lay.xc[k]
        for side in (-1, +1):
            cand = [m for m in msrs if m["side"] == side]
            m = min(cand, key=lambda q: abs(q["xc"] - xlp))
            pts = crossover_route(lay, m, xlp, units[k])
            mb_pipe(mb, pts, r_co, 0, bend=2.6, flange_every=6.0, flange_mat=1)
            if side < 0 and k == lay.lps[0]:
                routes["crossover"] = pts
                routes["msr_followed"] = m
    mb.finish("steam_piping", [mats["lagging"], mats["pipe_dark"]], part="interior", sharp=40)
    return routes


# ---------------------------------------------------------------------------
# Condensers
# ---------------------------------------------------------------------------
def bank_lattice(lay):
    """Tube centres relative to the shell centre line: dict with arrays (x_rel, z_rel) per bank, bank shape and hero choice."""
    p = Q("condenser_tube_pitch_factor", 1.5, "tube pitch / OD, estimate") * lay.tube_od
    n_bank = lay.cd_tubes // 2
    lane = Q("condenser_lane_width", 1.2, "central steam lane width (m), estimate")
    bw = Q("condenser_bank_width", 4.0, "bank width (m), estimate")
    nc = int(bw / p)
    rows = int(math.ceil(n_bank / (nc - 0.5)))
    dz = p * math.sqrt(3) / 2
    lane_s = Q("condenser_inner_lane", 0.34, "width of the steam lanes cut inside each bank (m), estimate")
    c_lane, r_lane = nc // 2, int(rows * 0.45)
    pts = []
    for r in range(rows):
        off = 0.0 if r % 2 == 0 else p / 2
        n_in = nc if r % 2 == 0 else nc - 1
        for c in range(n_in):  # a vertical and a horizontal steam lane split every bank into four tube nests
            pts.append((c * p + off + (lane_s if c >= c_lane else 0.0), -r * dz - (lane_s if r >= r_lane else 0.0), r, c))
    pts = pts[:n_bank]
    arr = np.array([(a, b) for a, b, _, _ in pts])
    rc = np.array([(r, c) for _, _, r, c in pts])
    x_east = lane / 2 + arr[:, 0]
    z_rel = arr[:, 1] - lay.tube_od / 2
    return dict(p=p, east_x=x_east, west_x=-x_east, z=z_rel, rc=rc, nc=nc, rows=rows, lane=lane, bw=bw, dz=dz,
                x_max=float(x_east.max()), height=float(-z_rel.min()),
                bank_w=float(x_east.max() - lane / 2 + p), lane_s=lane_s, c_lane=c_lane, r_lane=r_lane)


def emit_condensers(lay, mats, units):
    """Shell (south half removed), tube banks (instanced), tubesheets, support plates, waterboxes, hotwell, CW pipes."""
    bl = bank_lattice(lay)
    ay, L = lay.ax_y, lay.cd_len
    y0, y1 = ay - L / 2, ay + L / 2
    ycut = lay.cd_ycut
    zf, zb = lay.flange_z, lay.hotwell_bottom
    ztop = lay.bundle_top
    zbot = ztop - bl["height"] - lay.tube_od
    hw = lay.cd_w / 2
    out = dict(bl=bl, ztop=ztop, zbot=zbot, shells={})
    shell, inner, plates, wbox, cwp = MB(), MB(), MB(), MB(), MB()
    tube_all = []
    hero = None
    hero_cols = Q("handoff_block_cols", 9, "columns of the real-size tube block around the hero tube")
    hero_rows = Q("handoff_block_rows", 6, "rows of the real-size tube block around the hero tube")
    hero_excl = []
    for idx, k in enumerate(lay.lps):
        xc = lay.xc[k]
        wall = 0.10
        # side walls, north half only
        for sx in (-1, 1):
            mb_box(shell, (xc + sx * (hw - wall / 2), (ycut + y1 + 0.1) / 2, (zf + zb) / 2), (wall, y1 + 0.1 - ycut, zf - zb), 0)
        for sx in (-1, 1):  # cut faces in the cut grey
            mb_box(shell, (xc + sx * (hw - wall / 2), ycut + 0.01, (zf + zb) / 2), (wall, 0.02, zf - zb), 1)
        mb_box(shell, (xc, ycut + 0.01, zb + 0.05), (2 * hw, 0.02, 0.1), 1)
        # hotwell floor, end wall
        mb_box(shell, (xc, (ycut + y1 + 0.1) / 2, zb + 0.05), (2 * hw, y1 + 0.1 - ycut, 0.1), 0)
        mb_box(shell, (xc, y1 + 0.05, (zf + zb) / 2), (2 * hw, 0.1, zf - zb), 0)
        # top plate with the LP exhaust opening
        w_o = lay.lp_wid / 2 - 0.2
        yo0, yo1 = ay - w_o, ay + w_o
        for (ya, yb) in ((max(ycut, y0), max(ycut, yo0)), (yo1, y1 + 0.1)):
            if yb > ya + 1e-3:
                mb_box(shell, (xc, (ya + yb) / 2, zf - 0.1), (2 * hw, yb - ya, 0.2), 0)
        # hotwell water (kept half)
        h_w = PL("condenser.hotwell_volume_per_shell") / (lay.cd_w * L)
        mb_box(inner, (xc, (ycut + y1) / 2, zb + 0.1 + h_w / 2), (2 * hw - 0.2, y1 - ycut, h_w), 1)
        # tubesheets with the tube outline, waterboxes
        xs_o = bl["x_max"] + 0.5
        zc = (ztop + zbot) / 2
        zh = ztop - zbot + 0.8
        for sy, yy in ((1, y1),):  # the south tubesheet and waterbox belong to the removed half
            mb_box(plates, (xc, yy - 0.1, zc), (2 * xs_o, 0.16, zh), 1)  # tubesheet, tube ends flush with it
            wb_y = yy + sy * 0.9
            mb_box(wbox, (xc, wb_y, zc), (2 * xs_o + 0.3, 1.8, zh + 0.6), 1)
            mb_box(wbox, (xc, yy + sy * 0.1, zc), (2 * xs_o + 0.5, 0.12, zh + 0.8), 1)  # flange
        # tube support plates: one slab per tube nest (the steam lanes stay open), side links to the shell walls and legs
        od = lay.tube_od
        p_, c_l, r_l, ls = bl["p"], bl["c_lane"], bl["r_lane"], bl["lane_s"]
        x_in, x_out = bl["lane"] / 2 - 0.04, bl["lane"] / 2 + bl["bank_w"] - p_ / 2 + 0.04
        x_mid0 = bl["lane"] / 2 + (c_l - 1) * p_ + p_ / 2 + od / 2 + 0.02
        x_mid1 = bl["lane"] / 2 + c_l * p_ + ls - od / 2 - 0.02
        z_mid0 = ztop - (r_l - 1) * bl["dz"] - od - 0.02
        z_mid1 = ztop - r_l * bl["dz"] - ls + 0.02
        nests = [(x_in, x_mid0, ztop + 0.03, z_mid0), (x_mid1, x_out, ztop + 0.03, z_mid0),
                 (x_in, x_mid0, z_mid1, zbot - 0.03), (x_mid1, x_out, z_mid1, zbot - 0.03)]
        e_ = 0.12  # plates stand proud of the nests so they read as frames between the tube forests
        for yp in [ycut + 2.6, ycut + 5.0]:
            for sx in (-1, 1):
                for (xa_, xb_, za_, zb_) in nests:
                    mb_box(plates, (xc + sx * (xa_ + xb_) / 2, yp, (za_ + zb_) / 2), (xb_ - xa_ + 2 * e_, 0.07, za_ - zb_ + 2 * e_), 1)
                mb_box(plates, (xc + sx * (x_out + hw - 0.1) / 2, yp, zc), (hw - 0.1 - x_out, 0.07, ztop - zbot), 1)   # link to the wall
        for sx in (-1, 1):  # support tray under each bank, standing on legs
            xm_ = xc + sx * (x_in + x_out) / 2
            mb_box(plates, (xm_, (ycut + y1) / 2, zbot - 0.25), (x_out - x_in + 0.3, y1 - ycut, 0.14), 1)
            for yl in (ycut + 0.4, ycut + 3.8, y1 - 0.5):
                for xl in (x_in + 0.1, x_out - 0.1):
                    mb_box(plates, (xc + sx * xl, yl, (zbot - 0.32 + zb) / 2), (0.22, 0.22, zbot - 0.32 - zb), 1)
        # tubes (instanced), the hero block is drawn separately in the first shell
        for sx in (-1, 1):
            xs = xc + (bl["east_x"] if sx > 0 else bl["west_x"])
            zs = ztop + bl["z"]
            P = np.stack([xs, np.full_like(xs, 0.5 * (ycut + y1)), zs], axis=1)
            if idx == 0 and sx > 0:
                rc = bl["rc"]
                excl = (rc[:, 0] < hero_rows) & (rc[:, 1] >= (bl["nc"] - 1 - hero_cols) + 1)
                excl &= True
                hero_excl = np.where(excl)[0]
                keep = ~excl
                tube_all.append(P[keep])
            else:
                tube_all.append(P)
        out["shells"][k] = dict(xc=xc, y0=y0, y1=y1, zf=zf, zb=zb, w_o=w_o, hotwell_level=zb + 0.1 + h_w)
    shell.finish("condenser_shells", [mats["casing"], mats["cut"]], part="interior", sharp=35, bevel=0.02)
    inner.finish("condenser_hotwell_water", [mats["casing"], mats["water"]], part="interior", sharp=35)
    plates.finish("condenser_plates", [mats["steel_clad"], mats["blade"]], part="interior", sharp=35)
    wbox.finish("condenser_waterboxes", [mats["casing"], mats["paint_green"]], part="interior", sharp=35, bevel=0.03)
    tm = MB()
    hl = (y1 - ycut) / 2
    ro_, ri_ = lay.tube_od / 2, lay.tube_od / 2 - 0.0015  # inner radius exaggerated a little so the hole reads at distance
    t6 = np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6
    ring = np.stack([np.cos(t6), np.zeros(6), np.sin(t6)], axis=1)
    for r_, flip in ((ro_, False), (ri_, True)):
        Pq = np.stack([ring * r_ + [0, -hl, 0], ring * r_ + [0, hl, 0]])
        Vq, Fq = surf(Pq)
        tm.add(Vq, Fq[:, ::-1] if flip else Fq, 0)
    Pa = np.stack([ring * ro_ + [0, -hl, 0], ring * ri_ + [0, -hl, 0]])
    Va, Fa = surf(Pa)
    tm.add(Va, Fa, 0)
    tt = template_mesh("cond_tube_template", tm, [mats["copper_tube"]])
    pts = np.concatenate(tube_all)
    instance_points("condenser_tubes", pts, tt)
    out["hero_idx"] = hero_excl
    out["n_tubes"] = len(pts)
    return out


# ---------------------------------------------------------------------------
# Detail insert at handoff_2: real-size tubes, condensate film, droplets, cut hero tube with water inside
# ---------------------------------------------------------------------------
def mb_hollow_tube(mb, p0, p1, r_o, r_i, mat=0, sides=28, a_keep=None):
    """Tube of wall r_o - r_i along p0 -> p1 (axis along y here). a_keep = (a0, a1) angle range kept (rad, in the x-z plane
    from +x toward +z); None = full ring."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if a_keep is None:
        t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        full = True
    else:
        t = np.linspace(a_keep[0], a_keep[1], sides // 2 * 2)
        full = False
    ring = np.stack([np.cos(t), np.zeros_like(t), np.sin(t)], axis=1)
    for r, flip in ((r_o, False), (r_i, True)):
        P = np.stack([p0 + ring * r, p1 + ring * r])
        V, F = surf(P, closed_v=full)
        mb.add(V, F[:, ::-1] if flip else F, mat)
    for p in (p0, p1):
        Po = p + ring * r_o
        Pi = p + ring * r_i
        P = np.stack([Po, Pi])
        V, F = surf(P, closed_v=full)
        mb.add(V, F if p is p1 else F[:, ::-1], mat)
    if not full:
        for ti in (t[0], t[-1]):
            d = np.array([math.cos(ti), 0, math.sin(ti)])
            q = np.array([p0 + d * r_i, p0 + d * r_o, p1 + d * r_o, p1 + d * r_i])
            mb.add(q, np.array([[0, 1, 2, 3]]) if ti == t[0] else np.array([[3, 2, 1, 0]]), mat)


def uv_sphere(c, r, sx=1.0, sy=1.0, sz=1.0, nu=14, nv=8):
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0, np.pi, nv + 1)
    P = np.zeros((nv + 1, nu, 3))
    for i, vv in enumerate(v):
        P[i, :, 0] = c[0] + r * sx * math.sin(vv) * np.cos(u)
        P[i, :, 1] = c[1] + r * sy * math.sin(vv) * np.sin(u)
        P[i, :, 2] = c[2] + r * sz * math.cos(vv)
    return surf(P)


def emit_handoff_detail(lay, mats, cond):
    bl = cond["bl"]
    k0 = lay.lps[0]
    sh = cond["shells"][k0]
    xc = sh["xc"]
    ay = lay.ax_y
    od, wall = lay.tube_od, lay.tube_wall
    r_o, r_i = od / 2, od / 2 - wall
    y_h = lay.cd_ycut + Q("handoff_y_offset", 0.9, "handoff_2 distance north of the shell cut plane (m)")
    ids = cond["hero_idx"]
    xs = xc + bl["east_x"][ids]
    zs = cond["ztop"] + bl["z"][ids]
    rc = bl["rc"][ids]
    hero_i = int(np.where((rc[:, 0] == 0) & (rc[:, 1] == rc[:, 1].max()))[0][0]) if len(ids) else 0
    # hero = east-most tube of the top row
    top = np.where(rc[:, 0] == 0)[0]
    hero_i = int(top[np.argmax(xs[top])])
    x_h, z_h = float(xs[hero_i]), float(zs[hero_i])
    y_a, y_b = lay.cd_ycut, ay + lay.cd_len / 2
    w0, w1 = y_h - 0.45, y_h + 0.45
    mb = MB()
    water = MB()
    film = MB()
    drops = MB()
    rng = np.random.default_rng(7)
    for i in range(len(ids)):
        x, z = float(xs[i]), float(zs[i])
        if i == hero_i:
            mb_hollow_tube(mb, (x, y_a, z), (x, w0, z), r_o, r_i, 0)
            mb_hollow_tube(mb, (x, w1, z), (x, y_b, z), r_o, r_i, 0)
            mb_hollow_tube(mb, (x, w0, z), (x, w1, z), r_o, r_i, 0, a_keep=(math.radians(62), math.radians(330)), sides=40)
            mb_cyl(water, (x, y_a, z), (x, y_b, z), r_i * 0.999, 0, 28, caps=True)
        else:
            mb_hollow_tube(mb, (x, y_a, z), (x, y_b, z), r_o, r_i, 0)
        # condensate film patches on the upper side, longer and thicker on lower rows
        for _ in range(int(rng.integers(2, 5))):
            yc = y_h + rng.uniform(-0.6, 0.6)
            ln = rng.uniform(0.08, 0.35)
            a_c = rng.uniform(math.radians(70), math.radians(110))
            spread = rng.uniform(math.radians(50), math.radians(85))
            ny, na = 9, 12
            tt = np.linspace(-1, 1, ny)
            aa = np.linspace(a_c - spread, a_c + spread, na)
            P = np.zeros((ny, na, 3))
            for a_i, a in enumerate(aa):
                th = 0.00035 + 0.00045 * np.cos(tt * np.pi / 2) * (1 - abs(a - a_c) / spread * 0.6)
                rr = r_o + th
                P[:, a_i, 0] = x + rr * math.cos(a)
                P[:, a_i, 1] = yc + tt * ln / 2
                P[:, a_i, 2] = z + rr * math.sin(a)
            V, F = surf(P, closed_v=False)
            film.add(V, F, 0)
        # hanging droplets below the tube and stuck ones on the sides
        for _ in range(int(rng.integers(2, 6))):
            yc = y_h + rng.uniform(-0.6, 0.6)
            a = math.radians(rng.choice([270, 255, 285, 200, 340]) + rng.uniform(-6, 6))
            rd = rng.uniform(0.0008, 0.0022)
            c = (x + (r_o + rd * 0.55) * math.cos(a), yc, z + (r_o + rd * 0.55) * math.sin(a))
            V, F = uv_sphere(c, rd, 1.0, 1.0, 1.25 if a > math.radians(240) and a < math.radians(300) else 0.85)
            drops.add(V, F, 0)
    # hero droplet on the top of the hero tube
    rd = Q("hero_droplet_radius", 0.0046, "hero droplet radius (m), estimate")
    c = (x_h, y_h, z_h + r_o + rd * 0.7)
    V, F = uv_sphere(c, rd, 1.0, 1.1, 0.85, nu=32, nv=18)
    drops.add(V, F, 0)
    mb.finish("detail_condenser_tubes", [mats["copper_tube"]], part="detail", sharp=50)
    water.finish("detail_tube_water", [mats["water"]], part="detail", sharp=60)
    film.finish("detail_condensate_film", [mats["film"]], part="detail", sharp=60)
    drops.finish("detail_droplets", [mats["film"]], part="detail", sharp=60)
    return dict(handoff_2=(x_h, y_h, z_h + r_o), m3_start=(x_h, y_h, z_h), x_h=x_h, y_h=y_h, z_h=z_h, tube_y=(ay - lay.cd_len / 2, y_b), hero_r=r_o)


# ---------------------------------------------------------------------------
# Routes (centerline + the pipe that follows it)
# ---------------------------------------------------------------------------
class Route:
    def __init__(self):
        self.pts = []

    def add(self, pts):
        for p in pts:
            p = np.asarray(p, float)
            if self.pts and np.linalg.norm(p - self.pts[-1]) < 1e-6:
                continue
            self.pts.append(p)

    def pipe(self, mb, points, r, bend=None, mat=0, **kw):
        fp = mb_pipe(mb, points, r, mat, bend=bend, **kw)
        self.add(fp)

    def line(self, points):
        self.add(points)

    def array(self):
        return np.array(self.pts)


def cut_hvessel(shell_mb, x0, x1, y, z, R, mats_idx=(0, 1), dome_f=0.5, thick=0.04, tubes=None):
    a0, a1 = kept_range()
    dome = R * dome_f
    t = np.linspace(0, math.pi / 2, 7)
    contour = [(x0 - dome * math.sin(a), R * math.cos(a)) for a in t[::-1]] + [(x1 + dome * math.sin(a), R * math.cos(a)) for a in t]
    contour[0] = (contour[0][0], 0.04)
    contour[-1] = (contour[-1][0], 0.04)
    mb_revolve_poly(shell_mb, offset_ring(contour, thick), 0.0, None, a0, a1, mats_idx[0], mats_idx[1], 64, yz=(y, z))


def emit_feedwater(lay, mats, cond, det, units):
    """Condensate pumps, LP heaters, feedwater pumps, HP heaters, piping. Returns routes of the followed water."""
    ay, deck = lay.ax_y, lay.deck
    k0 = lay.lps[0]
    sh = cond["shells"][k0]
    zb = lay.hotwell_bottom
    z_floor = zb - 1.0
    z_low = zb - 0.65
    mb = MB()        # equipment
    pipes = MB()     # piping
    shells = MB()    # cut heater shells
    r_cond = PL("condensate_feedwater.condensate_header_id") / 2
    r_fw = PL("condensate_feedwater.feedwater_line_id") / 2
    R = {}
    # ---- hotwell and condensate pumps ----
    xo = det["x_h"] + 0.0145
    y_h = det["y_h"]
    n_cp = int(PL("condensate_feedwater.condensate_pump_count"))
    x_cp = [lay.xc[k0] - 11.0 + 2.6 * i for i in range(n_cp)]
    y_p = ay - 10.4
    can_h = 5.2
    for i, x in enumerate(x_cp):
        vcan_pump(mb, x, y_p, z_floor, (0, 1), can_h=can_h, can_r=0.62, motor_h=2.2)
    z_head = z_floor + can_h + 0.3
    x_riser = x_cp[0] + 0.4
    # nozzle stub at the hotwell bottom
    mb_cyl(pipes, (xo, y_h, zb + 0.2), (xo, y_h, z_low), 0.32, 0, 20)
    r1 = Route()
    r1.line([(xo, y_h, zb + 0.2)])
    # condensate line: nozzle -> pump 0 suction -> can -> head -> riser -> LP heater string 0
    r1.pipe(pipes, [(xo, y_h, z_low), (xo, y_p, z_low), (x_cp[0], y_p, z_low)], r_cond * 0.62, bend=1.4)
    r1.line([(x_cp[0], y_p, z_low), (x_cp[0], y_p, z_head)])
    # other pumps feed the same header (scenery)
    for x in x_cp[1:]:
        pipes_pts = [(x, y_p, z_low), (x, y_p - 0.0, z_low - 0.0), (xo, y_p, z_low)]
        mb_pipe(pipes, [(x, y_p, z_low), (xo, y_p, z_low)], r_cond * 0.5, 0, flanges=False)
    for x in x_cp[1:]:
        mb_pipe(pipes, [(x, y_p, z_head), (x, y_p - 1.5, z_head), (x_riser, y_p - 1.5, z_head)], 0.26, 0, bend=0.8, flanges=False)
    z_dk = deck + 1.8
    y_hdr = ay - 17.5
    n_lp = int(PL("condensate_feedwater.lp_heater_stages"))
    x_lp0 = Q("lp_heater_x0", 106.0, "first LP heater centre x (m) of the followed string")
    L_lp, R_lp = Q("lp_heater_length", 9.0, "LP heater shell length (m)"), Q("lp_heater_diameter", 2.0, "LP heater shell diameter (m)") / 2
    sp_lp = L_lp + 2.2
    y_s1 = ay - 19.8
    z_s = deck + 1.0 + R_lp
    xs_lp = [x_lp0 + sp_lp * i for i in range(n_lp)]
    dome_lp = R_lp * 0.5
    r1.pipe(pipes, [(x_cp[0], y_p, z_head), (x_cp[0], y_p, z_head + 0.2), (x_riser, y_p - 1.5, z_head + 0.2)], 0.3, bend=1.0)
    pts = [(x_riser, y_p - 1.5, z_head + 0.2), (x_riser, ay - 11.9, z_head + 0.2), (x_riser, ay - 11.9, z_dk), (x_riser, y_hdr, z_dk),
           (xs_lp[0] - L_lp / 2 - dome_lp - 1.2, y_hdr, z_dk), (xs_lp[0] - L_lp / 2 - dome_lp - 1.2, y_s1, z_s),
           (xs_lp[0] - L_lp / 2 - dome_lp, y_s1, z_s)]
    r1.pipe(pipes, pts, r_cond * 0.62, bend=1.6, flange_every=9.0)
    # LP heater string 0 (cut open, tubes inside) then the other strings (closed shells)
    tube_pts, tube_hp = [], []
    for i, xcn in enumerate(xs_lp):
        cut_hvessel(shells, xcn - L_lp / 2, xcn + L_lp / 2, y_s1, z_s, R_lp, (0, 1), 0.5)
        for xs in (xcn - L_lp * 0.3, xcn + L_lp * 0.3):
            mb_box(mb, (xs, y_s1, (deck + z_s - R_lp) / 2 + 0.0), (0.8, R_lp * 1.4, z_s - R_lp - deck), 0)
        tube_pts += heater_tubes(xcn, y_s1, z_s, R_lp)
        r1.line([(xcn - L_lp / 2 - dome_lp, y_s1, z_s), (xcn - L_lp / 2 + 0.15, y_s1 + 0.512, z_s - 0.32),
                 (xcn + L_lp / 2 - 0.15, y_s1 + 0.512, z_s - 0.32), (xcn + L_lp / 2 + dome_lp, y_s1, z_s)])
        if i + 1 < n_lp:
            r1.pipe(pipes, [(xcn + L_lp / 2 + dome_lp, y_s1, z_s), (xs_lp[i + 1] - L_lp / 2 - dome_lp, y_s1, z_s)], r_cond * 0.62, flanges=False)
    # FW pump set 0
    x_fp = xs_lp[-1] + L_lp / 2 + dome_lp + Q("fw_pump_gap", 5.0, "gap between the last LP heater and the FW pump suction")
    z_fp = deck + 1.2 + 0.7
    r1.pipe(pipes, [(xs_lp[-1] + L_lp / 2 + dome_lp, y_s1, z_s), (x_fp, y_s1, z_s)], r_cond * 0.62, flanges=False)
    r1_end = r1
    R["condensate_line"] = r1
    fw_pump_xs = fw_pump_set(mb, pipes, x_fp, y_s1, z_s, deck)
    r2 = Route()
    r2.line([(x_fp, y_s1, z_s)])
    r2.line([(fw_pump_xs["disch"][0], y_s1, z_s), fw_pump_xs["disch"]])
    R["feedwater_pumps"] = r2
    # HP heaters, string 0 on row S2
    n_hp = int(PL("condensate_feedwater.hp_heater_stages"))
    L_hp, R_hp = Q("hp_heater_length", 10.5, "HP heater shell length (m)"), Q("hp_heater_diameter", 2.4, "HP heater shell diameter (m)") / 2
    y_s2 = ay - 22.5
    z_h2 = deck + 1.0 + R_hp
    x_hp0 = Q("hp_heater_x0", 146.0, "first (east) HP heater centre x (m) of the followed string")
    xs_hp = [x_hp0 - (L_hp + 2.5) * i for i in range(n_hp)]
    dome_hp = R_hp * 0.5
    r3 = Route()
    xd, yd, zd = fw_pump_xs["disch"]
    pts = [(xd, yd, zd), (xd, yd, zd + 1.6), (xd, y_s2, zd + 1.6), (xs_hp[0] + L_hp / 2 + dome_hp + 0.6, y_s2, zd + 1.6),
           (xs_hp[0] + L_hp / 2 + dome_hp + 0.6, y_s2, z_h2), (xs_hp[0] + L_hp / 2 + dome_hp, y_s2, z_h2)]
    r3.line([(xd, yd, zd)])
    r3.pipe(pipes, pts, r_fw * 1.8, bend=1.4, flange_every=8.0)
    for i, xcn in enumerate(xs_hp):
        cut_hvessel(shells, xcn - L_hp / 2, xcn + L_hp / 2, y_s2, z_h2, R_hp, (0, 1), 0.5)
        for xs in (xcn - L_hp * 0.3, xcn + L_hp * 0.3):
            mb_box(mb, (xs, y_s2, (deck + z_h2 - R_hp) / 2), (0.8, R_hp * 1.4, z_h2 - R_hp - deck), 0)
        tube_hp += heater_tubes(xcn, y_s2, z_h2, R_hp)
        r3.line([(xcn + L_hp / 2 + dome_hp, y_s2, z_h2), (xcn + L_hp / 2 - 0.15, y_s2 + 0.512, z_h2 - 0.32),
                 (xcn - L_hp / 2 + 0.15, y_s2 + 0.512, z_h2 - 0.32), (xcn - L_hp / 2 - dome_hp, y_s2, z_h2)])
        if i + 1 < n_hp:
            r3.pipe(pipes, [(xcn - L_hp / 2 - dome_hp, y_s2, z_h2), (xs_hp[i + 1] + L_hp / 2 + dome_hp, y_s2, z_h2)], r_fw * 1.8, flanges=False)
    R["hp_heaters"] = r3
    # feedwater line to the exit
    e = lay.conn["feedwater_exit"]
    x_last = xs_hp[-1] - L_hp / 2 - dome_hp
    x_dn = lay.x0 + 8.0
    r4 = Route()
    r4.line([(x_last, y_s2, z_h2)])
    pts = [(x_last, y_s2, z_h2), (x_last - 1.5, y_s2, z_h2), (x_last - 1.5, y_s2, z_h2 + 1.0), (x_dn, y_s2, z_h2 + 1.0),
           (x_dn, y_s2, e.z), (x_dn, e.y, e.z), (e.x, e.y, e.z)]
    r4.pipe(pipes, pts, r_fw * 1.8, bend=1.8, flange_every=9.0)
    R["feedwater_line"] = r4
    # other strings (scenery): LP strings 1, 2 on the north rows west, HP string 1 on N1 east, pump set 1 on N2 east
    n_lps = int(PL("condensate_feedwater.lp_heater_strings"))
    for s_i in range(1, n_lps):
        y_n = ay + (19.8 if s_i == 1 else 22.5)
        x_end = 101.5 - dome_lp
        xs_ = [x_end - L_lp / 2 - sp_lp * j - dome_lp for j in range(n_lp)]
        for j, xcn in enumerate(xs_):
            hvessel(mb, xcn - L_lp / 2, xcn + L_lp / 2, y_n, z_s, R_lp, 0, dome_lp, 32, 0)
            for xs in (xcn - L_lp * 0.3, xcn + L_lp * 0.3):
                mb_box(mb, (xs, y_n, (deck + z_s - R_lp) / 2), (0.8, R_lp * 1.4, z_s - R_lp - deck), 0)
            if j + 1 < n_lp:
                mb_pipe(pipes, [(xcn - L_lp / 2 - dome_lp, y_n, z_s), (xs_[j + 1] + L_lp / 2 + dome_lp, y_n, z_s)], r_cond * 0.6, 0, flanges=False)
    n_hs = int(PL("condensate_feedwater.heater_strings"))
    for s_i in range(1, n_hs):
        y_n = ay + 19.8
        for j in range(n_hp):
            xcn = x_hp0 - (L_hp + 2.5) * j
            hvessel(mb, xcn - L_hp / 2, xcn + L_hp / 2, y_n, z_h2, R_hp, 0, dome_hp, 32, 0)
            for xs in (xcn - L_hp * 0.3, xcn + L_hp * 0.3):
                mb_box(mb, (xs, y_n, (deck + z_h2 - R_hp) / 2), (0.8, R_hp * 1.4, z_h2 - R_hp - deck), 0)
            if j + 1 < n_hp:
                mb_pipe(pipes, [(xcn - L_hp / 2 - dome_hp, y_n, z_h2), (xcn - L_hp - 2.5 + L_hp / 2 + dome_hp, y_n, z_h2)], r_fw * 1.8, 0, flanges=False)
    if int(PL("condensate_feedwater.feedwater_pump_count")) > 1:
        fw_pump_set(mb, pipes, x_fp, ay + 22.5, z_s, deck)
    # instanced heater tubes
    if tube_pts:
        tm = MB()
        mb_cyl(tm, (-L_lp / 2 + 0.2, 0, 0), (L_lp / 2 - 0.2, 0, 0), 0.0095, 0, 6, caps=False)
        tt = template_mesh("heater_tube_template", tm, [mats["copper_tube"]])
        instance_points("heater_tubes_lp", np.array(tube_pts), tt)
    if tube_hp:
        tm = MB()
        mb_cyl(tm, (-L_hp / 2 + 0.2, 0, 0), (L_hp / 2 - 0.2, 0, 0), 0.0095, 0, 6, caps=False)
        tt = template_mesh("heater_tube_template_hp", tm, [mats["copper_tube"]])
        instance_points("heater_tubes_hp", np.array(tube_hp), tt)
    mb.finish("feedwater_equipment", [mats["casing"], mats["gen_paint"]], part="interior", sharp=35, bevel=0.02)
    pipes.finish("feedwater_piping", [mats["lagging"]], part="interior", sharp=40)
    shells.finish("heater_shells", [mats["paint_green"], mats["cut"]], part="interior", sharp=35)
    R["info"] = dict(x_cp=x_cp, y_p=y_p, z_head=z_head, z_low=z_low, xo=xo, xs_lp=xs_lp, y_s1=y_s1, z_s=z_s, xs_hp=xs_hp, y_s2=y_s2,
                     z_h2=z_h2, L_lp=L_lp, L_hp=L_hp, dome_lp=dome_lp, dome_hp=dome_hp)
    return R


def heater_tubes(xc, y, z, R):
    """Instance points of the heater tube bundle (kept half) with one tube at (y + 0.512, z - 0.32)."""
    pts = []
    p = 0.032
    for iy in range(-int(R * 0.7 / p), int(R * 0.7 / p) + 1):
        for iz in range(-int(R * 0.7 / p), int(R * 0.7 / p) + 1):
            yr, zr = iy * p, iz * p
            if math.hypot(yr, zr) > R * 0.72 or zr > 0.46 * yr - 0.02:
                continue
            pts.append((xc, y + yr, z + zr))
    return pts


def fw_pump_set(mb, pipes, x_suction, y, z, deck):
    """Turbine driven feedwater pump set: pump (west) with suction at x_suction, gearbox, steam turbine driver (east).
    Returns dict(disch=point)."""
    zc = z
    x0 = x_suction
    mb_cyl(mb, (x0, y, zc), (x0 + 3.2, y, zc), 0.75, 0, 32)                         # pump barrel
    mb_cyl(mb, (x0 + 1.3, y, zc), (x0 + 1.3, y, zc + 1.2), 0.55, 0, 24)              # discharge casing
    mb_box(mb, (x0 + 3.9, y, zc), (1.4, 1.8, 1.8), 1)                                # gearbox
    mb_cyl(mb, (x0 + 4.6, y, zc), (x0 + 10.5, y, zc), 1.15, 1, 36)                   # turbine casing
    for k in range(8):
        xr = x0 + 4.9 + k * 0.7
        mb_cyl(mb, (xr, y, zc), (xr + 0.1, y, zc), 1.25, 1, 36)
    mb_box(mb, (x0 + 8.2, y, zc - 1.9), (2.2, 2.0, 1.4), 1)                          # exhaust duct
    mb_box(mb, (x0 + 1.6, y, (deck + zc - 0.75) / 2), (3.2, 1.6, zc - 0.75 - deck), 0)  # pedestal
    mb_box(mb, (x0 + 7.6, y, (deck + zc - 1.15) / 2), (5.4, 2.2, zc - 1.15 - deck), 0)
    disch = (x0 + 1.3, y, zc + 1.35)
    mb_cyl(pipes, (x0 + 1.3, y, zc + 1.0), (x0 + 1.3, y, zc + 1.35), 0.25, 0, 16)
    return dict(disch=disch)


# ---------------------------------------------------------------------------
# Circulating water pipes
# ---------------------------------------------------------------------------
def cw_geometry(lay, cond):
    ay = lay.ax_y
    return dict(y_sup=ay - 10.3, y_ret=ay + 10.3, z_sup=lay.pipe_z, z_ret=lay.pipe_z - 4.4,
                x_sup_branch=(lay.xc[lay.lps[-2]] + lay.xc[lay.lps[-1]]) / 2 if len(lay.lps) > 1 else lay.xc[lay.lps[0]] + 9.0,
                x_ret_branch=lay.conn["cw_return_exit"].x)


def emit_cw(lay, mats, cond, det):
    ay = lay.ax_y
    g = cw_geometry(lay, cond)
    mb = MB()
    r_p = lay.pipe_r
    r_b = min(r_p * 0.8, 1.25)
    zc = (cond["ztop"] + cond["zbot"]) / 2
    xs = [lay.xc[k] for k in lay.lps]
    sup, ret = lay.conn["cw_supply_entry"], lay.conn["cw_return_exit"]
    # supply: entry -> branch x -> header y_sup -> risers into the south waterboxes
    y_wb_s = ay - lay.cd_len / 2 - 0.9
    y_wb_n = ay + lay.cd_len / 2 + 0.9
    sup_main = [(sup.x, sup.y, sup.z), (sup.x, sup.y - 4.0, sup.z), (g["x_sup_branch"], sup.y - 4.0, sup.z),
                (g["x_sup_branch"], g["y_sup"], g["z_sup"]), (xs[0], g["y_sup"], g["z_sup"])]
    # header (all shells) and branch drawn as one network; the followed path is the entry -> shell 0 route
    mb_pipe(mb, [(max(xs) + 0.0, g["y_sup"], g["z_sup"]), (g["x_sup_branch"], g["y_sup"], g["z_sup"])], r_p, 0, bend=2.0, flange_every=9.0)
    mb_pipe(mb, sup_main, r_p, 0, bend=4.5, flange_every=9.0)
    ret_main = [(xs[0], g["y_ret"], g["z_ret"]), (g["x_ret_branch"], g["y_ret"], g["z_ret"]),
                (g["x_ret_branch"], ret.y - 4.0, g["z_ret"]), (g["x_ret_branch"], ret.y - 4.0, ret.z), (ret.x, ret.y, ret.z)]
    mb_pipe(mb, [(xs[-1], g["y_ret"], g["z_ret"]), (xs[0], g["y_ret"], g["z_ret"])], r_p, 0, bend=2.0, flange_every=9.0)
    mb_pipe(mb, ret_main[1:], r_p, 0, bend=4.5, flange_every=9.0)
    # risers (all shells)
    for x in xs:
        mb_pipe(mb, [(x, g["y_sup"], g["z_sup"]), (x, g["y_sup"], zc), (x, y_wb_s, zc)], r_b, 0, bend=1.6, flange_every=99)
        mb_pipe(mb, [(x, y_wb_n, zc), (x, g["y_ret"], zc), (x, g["y_ret"], g["z_ret"])], r_b, 0, bend=1.6, flange_every=99)
    mb.finish("cw_pipes", [mats["pipe_dark"]], part="interior", sharp=40)
    # followed routes
    r_in, r_up, r_tube, r_out = Route(), Route(), Route(), Route()
    xa = xs[0]
    pin = pipe_pts(sup_main, 4.5)
    r_in.add(pin)
    riser = [(xa, g["y_sup"], g["z_sup"]), (xa, g["y_sup"], zc), (xa, y_wb_s, zc)]
    r_in.add(pipe_pts(riser, 1.6))
    y_a, y_b = det["tube_y"]
    x_h, z_h, y_h = det["x_h"], det["z_h"], det["y_h"]
    r_in.add([(xa + 0.5 * (x_h - xa), y_wb_s + 0.7, zc + 0.5 * (z_h - zc)), (x_h, y_a - 0.4, z_h), (x_h, y_a, z_h)])
    r_up.add([(x_h, y_a, z_h), (x_h, y_h, z_h)])
    r_tube.add([(x_h, y_h, z_h), (x_h, y_b, z_h)])
    r_out.add([(x_h, y_b, z_h), (x_h, y_b + 0.4, z_h), (xa + 0.5 * (x_h - xa), y_wb_n - 0.7, zc + 0.5 * (z_h - zc))])
    riser2 = [(xa, y_wb_n, zc), (xa, g["y_ret"], zc), (xa, g["y_ret"], g["z_ret"])]
    r_out.add(pipe_pts(riser2, 1.6))
    r_out.add(pipe_pts(ret_main, 4.5)[1:])
    return dict(cw_inlet_box=r_in, condenser_tube_upstream=r_up, condenser_tube=r_tube, cw_outlet_box=r_out)


# ---------------------------------------------------------------------------
# Paths of the followed molecules
# ---------------------------------------------------------------------------
def to_xyz(lay, xc, a, phi, r, sgn=1):
    return (xc + sgn * a, lay.ax_y + r * math.cos(phi), lay.shaft_z + r * math.sin(phi))


def unit_points(U, xc, lay, phi_in_deg):
    """Flow path of one unit (flow toward +x): central chamber spiral, then every row. Returns a list of xyz."""
    P = U["path"]
    r_ch = U["st"][0]["r_tip"] + 0.55
    a0, phi0, r0 = P[0]
    phi_in = math.radians(phi_in_deg)
    out = []
    n = 20
    for i in range(n):
        u = i / n
        e = smoothstep(u)
        out.append(to_xyz(lay, xc, a0 * u, phi_in + (phi0 - phi_in) * e, r_ch + (r0 - r_ch) * e))
    for a, phi, r in P:
        out.append(to_xyz(lay, xc, a, phi, r))
    return out


def hermite_pts(p0, t0, p1, t1, n=30):
    pts = L3.hermite(V3(p0), V3(t0), V3(p1), V3(t1), n)
    return [tuple(p) for p in pts]


def msr_inner_path(lay, m, i=0):
    """Path inside the followed MSR: inlet nozzle -> chevron passage -> centre -> lane through the tube bundle -> outlet nozzle."""
    ns, no, d = msr_nozzle(lay, m, "in")
    xg = msr_x_in(m, i)
    ym, zm = m["y"], m["z"]
    side_s = 1.0 if m["side"] < 0 else -1.0  # bank on the pit side
    yb = 1.30 * side_s
    pts = [(xg, ns[1], ns[2]), (xg, ym + yb + side_s * 0.35, zm - 0.62)]
    for dy in np.linspace(0.2, -0.2, 9) * side_s:
        pts.append((xg + float(np.interp(dy, [-0.2, -0.1, 0.0, 0.1, 0.2], [0.0, 0.014, 0.0, 0.014, 0.0])), ym + yb + dy, zm - 0.62))
    pts.append((xg, ym + yb - side_s * 0.45, zm - 0.62))
    pts += hermite_pts((xg, ym + yb - side_s * 0.45, zm - 0.62), (0, -side_s * 0.6, 0.15), (xg, ym, zm - 0.45), (0, -side_s * 0.2, 0.6), 12)[1:]
    pts.append((xg, ym, zm - 0.1))
    pts.append((xg, ym, zm + 0.25))
    return pts


def assemble_paths(lay, units, routes, msrs, cond, det, fw, cw, steam_pts):
    segs = {}
    ay = lay.ax_y
    hp, lp0 = units["hp"], units[lay.lps[0]]
    xc_hp, xc_lp = lay.xc["hp"], lay.xc[lay.lps[0]]
    segs["steam_valves"] = pipe_pts(steam_pts, 1.6)
    # HP turbine
    hp_pts = unit_points(hp, xc_hp, lay, 130.0)
    r_in = hp["st"][-1]["r_tip"] + 0.35
    phi_n = math.radians(228.0)
    noz_in = (xc_hp + 4.3, ay + r_in * math.cos(phi_n), lay.shaft_z + r_in * math.sin(phi_n))
    last, prev = V3(hp_pts[-1]), V3(hp_pts[-3])
    tan0 = (last - prev).normalized() * 0.9
    tan1 = V3((0.0, math.cos(phi_n), math.sin(phi_n))) * 0.9
    hp_pts += hermite_pts(last, tan0, noz_in, tan1, 14)[1:]
    segs["hp_turbine"] = hp_pts
    segs["crossunder"] = pipe_pts(routes["crossunder"], 2.2)
    m = routes["msr_followed"]
    segs["msr"] = msr_inner_path(lay, m, 0)
    segs["crossover"] = pipe_pts(routes["crossover"], 2.6)
    # LP turbine (flow toward +x): chamber at the end of the crossover
    lp_pts = unit_points(lp0, xc_lp, lay, 100.0)
    segs["lp_turbine"] = lp_pts
    # exhaust hood, down to the top of the hero tube
    last = V3(lp_pts[-1])
    prev = V3(lp_pts[-4])
    a_end = lp0["st"][-1]["a"] + lp0["st"][-1]["p"]
    phi_e = lp0["path"][-1][1]
    pb = (xc_lp + a_end + 0.30, ay + 2.0 * math.cos(phi_e), lay.shaft_z + 2.0 * math.sin(phi_e))
    ex = hermite_pts(last, (last - prev).normalized() * 1.2, pb, V3((0.35, 0, -0.9)) * 1.4, 16)
    x_h, y_h, z_h = det["x_h"], det["y_h"], det["z_h"]
    top = (x_h, y_h, det["handoff_2"][2])
    wp = (x_h, y_h, top[2] + 1.8)
    ex += hermite_pts(pb, V3((0.35, 0, -0.9)) * 6.0, wp, V3((0, 0, -1)) * 6.0, 28)[1:]
    ex += [(x_h, y_h, zz) for zz in np.linspace(wp[2], top[2], 6)[1:]]
    segs["condenser_shell"] = ex
    # return water: the droplet slides round the tube, falls to the hotwell and leaves through the outlet nozzle
    r_t = det["hero_r"]
    hot = [top]
    for a in np.linspace(math.pi / 2, 0.0, 9)[1:]:
        hot.append((x_h + (r_t + 0.0015) * math.cos(a), y_h, z_h + (r_t + 0.0015) * math.sin(a)))
    lvl = cond["shells"][lay.lps[0]]["hotwell_level"]
    xo = fw["info"]["xo"]
    hot += [(xo, y_h, zz) for zz in np.linspace(z_h, lvl, 40)[1:]]
    hot += [(xo, y_h, zz) for zz in np.linspace(lvl, lay.hotwell_bottom + 0.2, 10)[1:]]
    segs["hotwell"] = hot
    segs["condensate_line"] = [tuple(p) for p in fw["condensate_line"].array()]
    segs["feedwater_pumps"] = [tuple(p) for p in fw["feedwater_pumps"].array()]
    segs["hp_heaters"] = [tuple(p) for p in fw["hp_heaters"].array()]
    segs["feedwater_line"] = [tuple(p) for p in fw["feedwater_line"].array()]
    for k in ("cw_inlet_box", "condenser_tube_upstream", "condenser_tube", "cw_outlet_box"):
        segs[k] = [tuple(p) for p in cw[k].array()]
    return segs


def chain_segments(segs, order):
    """Make consecutive segments share their end points (the next one starts at the last point of the previous)."""
    for a, b in zip(order, order[1:]):
        if a in segs and b in segs:
            e = np.array(segs[a][-1])
            if np.linalg.norm(np.array(segs[b][0]) - e) > 1e-6:
                segs[b] = [tuple(e)] + list(segs[b])
    return segs


# ---------------------------------------------------------------------------
# Turbine hall: floors, frame, cladding, roof, crane
# ---------------------------------------------------------------------------
def corrugated(mb, x_a, x_b, z_a, z_b, fixed, axis, outward, mat=0, pitch=0.32, depth=0.07):
    """Corrugated metal sheet in a vertical plane. axis = 'x' (wall along x at y = fixed) or 'y' (wall along y at x = fixed).
    outward = +1 / -1 direction of the face normal. Double sided."""
    n = max(int((x_b - x_a) / pitch), 1)
    prof = []
    for i in range(n):
        u0 = x_a + (x_b - x_a) * i / n
        du = (x_b - x_a) / n
        prof += [(u0, 0.0), (u0 + du * 0.22, depth), (u0 + du * 0.5, depth), (u0 + du * 0.72, 0.0)]
    prof.append((x_b, 0.0))
    prof = np.array(prof)
    P = np.zeros((2, len(prof), 3))
    for r, z in enumerate((z_a, z_b)):
        if axis == "x":
            P[r, :, 0] = prof[:, 0]
            P[r, :, 1] = fixed + outward * prof[:, 1]
        else:
            P[r, :, 1] = prof[:, 0]
            P[r, :, 0] = fixed + outward * prof[:, 1]
        P[r, :, 2] = z
    V, F = surf(P, closed_v=False)
    flip = (outward < 0) ^ (axis == "y")
    mb.add(V, F[:, ::-1] if flip else F, mat)
    mb.add(V, F if flip else F[:, ::-1], mat)


def hbeam(mb, c, axis, length, d=0.8, bf=0.4, t=0.05, mat=0):
    """H section along `axis` ('z' vertical, 'x', 'y'), web in the plane of the long wall (web normal = y or x)."""
    c = np.asarray(c, float)
    if axis == "z":
        mb_box(mb, c, (t, d, length), mat)
        for s_ in (-1, 1):
            mb_box(mb, c + [0, s_ * (d / 2 - t / 2), 0], (bf, t, length), mat)
    elif axis == "x":
        mb_box(mb, c, (length, t, d), mat)
        for s_ in (-1, 1):
            mb_box(mb, c + [0, 0, s_ * (d / 2 - t / 2)], (length, bf, t), mat)


def truss(mb, y0, y1, x, z_top, depth, mat=0, panels=12):
    """Warren roof truss across the hall at x (chords + diagonals as thin boxes)."""
    ys = np.linspace(y0, y1, panels + 1)
    zb = z_top - depth
    mb_box(mb, (x, (y0 + y1) / 2, z_top - 0.12), (0.5, y1 - y0, 0.25), mat)
    mb_box(mb, (x, (y0 + y1) / 2, zb + 0.12), (0.5, y1 - y0, 0.25), mat)
    for i in range(panels):
        a = (ys[i], zb if i % 2 == 0 else z_top)
        b = (ys[i + 1], z_top if i % 2 == 0 else zb)
        L_ = math.hypot(b[0] - a[0], b[1] - a[1])
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        R_ = np.array([[1, 0, 0], [0, math.cos(ang), -math.sin(ang)], [0, math.sin(ang), math.cos(ang)]])
        mb_box(mb, (x, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2), (0.3, L_, 0.22), mat, rot=R_)


def louvre(mb, c, w, h, axis, outward, mat, n=10):
    """Louvre grille: n slats (boxes) in a frame."""
    c = np.asarray(c, float)
    for i in range(n):
        z = c[2] - h / 2 + h * (i + 0.5) / n
        if axis == "x":
            mb_box(mb, (c[0], c[1] + outward * 0.12, z), (w, 0.2, 0.05), mat, rot=_rot_x(math.radians(-30 * outward)))
        else:
            mb_box(mb, (c[0] + outward * 0.12, c[1], z), (0.2, w, 0.05), mat, rot=_rot_y(math.radians(30 * outward)))
    if axis == "x":
        mb_box(mb, (c[0], c[1] + outward * 0.06, c[2]), (w + 0.2, 0.1, h + 0.2), mat + 1)
    else:
        mb_box(mb, (c[0] + outward * 0.06, c[1], c[2]), (0.1, w + 0.2, h + 0.2), mat + 1)


def _rot_x(a):
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _rot_y(a):
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def wall_features(mb, lay, side, x_a, x_b, rng):
    """Doors, louvres and lit windows on a long wall (side -1 south / +1 north) between x_a and x_b.
    Material indices of mb: 0 cladding, 1 concrete, 2 louvre slats, 3 louvre frame, 4 door, 5 window, 6 steel."""
    y = lay.y0 if side < 0 else lay.y1
    out = -1 if side < 0 else 1
    g = lay.grade
    # concrete plinth
    mb_box(mb, ((x_a + x_b) / 2, y + out * 0.05, g + 1.4), (x_b - x_a, 0.5, 2.8 + 0.0), 1)
    # fascia
    mb_box(mb, ((x_a + x_b) / 2, y + out * 0.15, lay.roof - 0.9), (x_b - x_a, 0.35, 1.8), 6)
    # doors: big roller doors for the equipment hatches, personnel doors with canopies and lamps
    doors = ([(lay.x0 + 25.0, "roller"), (lay.x0 + 95.0, "roller"), (lay.x0 + 55.0, "pers"), (lay.x0 + 105.0, "pers"),
              (lay.x0 + 12.0, "pers")] if side < 0 else [(lay.x0 + 75.0, "roller"), (lay.x0 + 35.0, "pers")])
    for xd, kind in doors:
        if not (x_a + 5.0 < xd < x_b - 5.0):
            continue
        if kind == "roller":
            w_, h_ = 7.6, 7.2
            mb_box(mb, (xd, y + out * 0.10, g + h_ / 2), (w_ + 0.9, 0.3, h_ + 0.5), 6)        # frame
            mb_box(mb, (xd, y + out * 0.16, g + h_ / 2), (w_, 0.12, h_), 4)                      # door leaf
            for k_ in range(int(h_ / 0.45)):
                mb_box(mb, (xd, y + out * 0.235, g + 0.3 + k_ * 0.45), (w_, 0.03, 0.05), 6)      # slats
            mb_box(mb, (xd, y + out * 0.20, g + h_ + 0.55), (w_ + 1.0, 0.5, 0.6), 6)           # roller housing
        else:
            mb_box(mb, (xd, y + out * 0.10, g + 1.1), (1.7, 0.25, 2.5), 6)
            mb_box(mb, (xd, y + out * 0.17, g + 1.05), (1.3, 0.1, 2.15), 4)
            mb_box(mb, (xd, y + out * 1.0, g + 2.55), (2.6, 1.8, 0.12), 6)                       # canopy
        mb_box(mb, (xd + (4.9 if kind == "roller" else 1.6), y + out * 0.35, g + 4.1), (0.35, 0.3, 0.2), 5)  # wall lamp
    bay = 10.0
    xs = np.arange(lay.x0 + bay / 2, lay.x1, bay)
    for xb in xs:
        if not (x_a < xb < x_b):
            continue
        k = int(round((xb - lay.x0) / bay))
        if k % 2 == 1:
            louvre(mb, (xb, y, lay.roof - 5.2), 6.2, 2.8, "x", out, 2)
        if k % 3 == 0:  # lit windows
            for dx in (-1.6, 0.0, 1.6):
                mb_box(mb, (xb + dx, y + out * 0.07, g + 15.5), (1.1, 0.12, 1.5), 5)
                mb_box(mb, (xb + dx, y + out * 0.05, g + 15.5), (1.3, 0.1, 1.7), 6)
        # vertical pilaster at the column lines
        mb_box(mb, (xb - bay / 2, y + out * 0.17, (g + lay.roof) / 2), (0.45, 0.4, lay.roof - g), 6)
    return y, out


def emit_hall(lay, mats):
    rng = np.random.default_rng(3)
    g, deck, ay = lay.grade, lay.deck, lay.ax_y
    x0, x1, y0, y1, roof = lay.x0, lay.x1, lay.y0, lay.y1, lay.roof
    hw = lay.pit_hw
    px0, px1 = lay.pit_x0, lay.pit_x1
    # ---- floor and operating deck (pit left open) ----
    fl = MB()
    dk = MB()

    def ring_boxes(mb, z0, z1, mat=0):
        zc, th = (z0 + z1) / 2, z1 - z0
        mb_box(mb, ((x0 + px0) / 2, ay, zc), (px0 - x0, y1 - y0, th), mat)
        mb_box(mb, ((px1 + x1) / 2, ay, zc), (x1 - px1, y1 - y0, th), mat)
        mb_box(mb, ((px0 + px1) / 2, (y0 + ay - hw) / 2, zc), (px1 - px0, ay - hw - y0, th), mat)
        mb_box(mb, ((px0 + px1) / 2, (y1 + ay + hw) / 2, zc), (px1 - px0, y1 - ay - hw, th), mat)
    ring_boxes(fl, g - 1.0, g, 0)
    ring_boxes(dk, deck - 1.1, deck, 0)
    fl.finish("hall_floor", [mats["floor"]], part="interior", sharp=40, bevel=0.03)
    dk.finish("operating_deck", [mats["floor"]], part="interior", sharp=40, bevel=0.03)
    # deck support columns and handrails around the pit
    cl = MB()
    for xg in np.arange(x0 + 12, x1, 12.0):
        for yg in (y0 + 6.5, y1 - 6.5):
            if px0 - 2 < xg < px1 + 2 and abs(yg - ay) < hw + 1:
                continue
            mb_box(cl, (xg, yg, (g + deck - 1.1) / 2), (1.2, 1.2, deck - 1.1 - g), 0)
    for sy in (-1, 1):
        yy = ay + sy * (hw - 0.1)
        n = int((px1 - px0) / 2.5)
        for i in range(n + 1):
            mb_box(cl, (px0 + (px1 - px0) * i / n, yy, deck + 0.55), (0.06, 0.06, 1.1), 1)
        mb_box(cl, ((px0 + px1) / 2, yy, deck + 1.1), (px1 - px0, 0.06, 0.06), 1)
        mb_box(cl, ((px0 + px1) / 2, yy, deck + 0.6), (px1 - px0, 0.04, 0.04), 1)
    for sx, xx in ((-1, px0), (1, px1)):
        for yy in np.arange(ay - hw, ay + hw + 0.1, 2.5):
            mb_box(cl, (xx + sx * 0.1, yy, deck + 0.55), (0.06, 0.06, 1.1), 1)
        mb_box(cl, (xx + sx * 0.1, ay, deck + 1.1), (0.06, 2 * hw, 0.06), 1)
    cl.finish("deck_columns_rails", [mats["concrete"], mats["safety"]], part="interior", sharp=40, bevel=0.02)
    # ---- steel frame: wall columns every 10 m, crane runway, crane ----
    st = MB()
    bay = 10.0
    xs_c = np.arange(x0, x1 + 0.1, bay)
    for x in xs_c:
        for yy in (y0 + 0.7, y1 - 0.7):
            hbeam(st, (x, yy, (g + roof) / 2), "z", roof - g, 0.8, 0.45, 0.05, 0)
    rz = Q("crane_rail_z", 27.5, "crane runway beam centre height (m)")
    for yy in (y0 + 1.6, y1 - 1.6):
        mb_box(st, ((x0 + x1) / 2, yy, rz), (x1 - x0 - 1.0, 0.9, 1.3), 0)
        mb_box(st, ((x0 + x1) / 2, yy, rz + 0.72), (x1 - x0 - 1.0, 0.14, 0.14), 1)
        for x in xs_c:  # brackets
            mb_box(st, (x, yy + (0.6 if yy < ay else -0.6), rz - 0.8), (0.6, 1.2, 0.5), 0)
    st.finish("hall_frame", [mats["steel_structure"], mats["steel_dark"]], part="interior", sharp=40)
    cr = MB()
    xcr = Q("crane_x", lay.xc["lp_b"] if "lp_b" in lay.xc else lay.bx, "crane bridge position along the hall (m)")
    span = (y1 - 1.6) - (y0 + 1.6)
    for dx in (-1.9, 1.9):
        mb_box(cr, (xcr + dx, ay, rz + 1.5), (0.9, span, 1.7), 0)
        mb_box(cr, (xcr + dx, ay, rz + 2.4), (0.5, span, 0.1), 2)
    for yy in (y0 + 1.6, y1 - 1.6):
        mb_box(cr, (xcr, yy, rz + 1.0), (5.2, 1.4, 0.9), 1)
    mb_box(cr, (xcr, ay + 3.0, rz + 2.8), (3.4, 3.0, 1.0), 0)  # trolley
    mb_box(cr, (xcr, ay + 3.0, rz + 3.5), (1.6, 1.6, 0.9), 1)
    mb_cyl(cr, (xcr, ay + 3.0, rz + 2.3), (xcr, ay + 3.0, deck + 9.0), 0.04, 1, 8)
    mb_box(cr, (xcr, ay + 3.0, deck + 8.6), (0.8, 0.5, 0.7), 1)
    mb_box(cr, (xcr, ay + 3.0, deck + 8.0), (0.12, 0.3, 0.5), 1)
    cr.finish("bridge_crane", [mats["crane"], mats["steel_dark"], mats["safety"]], part="interior", sharp=40, bevel=0.02)
    # ---- exterior shell: kept (north, west, east walls) and removable (south wall panels, roof bays) ----
    cm = [mats["cladding"], mats["concrete"], mats["louvre"], mats["steel_structure"], mats["door"], mats["window_warm"],
          mats["steel_dark"]]
    z_cl0, z_cl1 = g + 2.8, roof - 1.8
    # north wall (kept)
    wn = MB()
    corrugated(wn, x0, x1, z_cl0, z_cl1, y1, "x", +1, 0)
    wall_features(wn, lay, +1, x0, x1, rng)
    wn.finish("wall_north", cm, part="exterior_kept", sharp=40)
    # south wall, three panels (removable)
    edges = np.linspace(x0, x1, 4)
    for i in range(3):
        ws = MB()
        corrugated(ws, edges[i], edges[i + 1], z_cl0, z_cl1, y0, "x", -1, 0)
        wall_features(ws, lay, -1, edges[i], edges[i + 1], rng)
        ws.finish(f"wall_south_{i}", cm, part="exterior_removable", sharp=40)
    # west and east walls (kept)
    for name, xx, out in (("wall_west", x0, -1), ("wall_east", x1, +1)):
        we = MB()
        corrugated(we, y0, y1, z_cl0, z_cl1, xx, "y", out, 0)
        mb_box(we, (xx + out * 0.05, ay, g + 1.4), (0.5, y1 - y0, 2.8), 1)
        mb_box(we, (xx + out * 0.15, ay, roof - 0.9), (0.35, y1 - y0, 1.8), 6)
        for yy in np.arange(y0 + 6, y1, 12.0):
            mb_box(we, (xx + out * 0.17, yy, (g + roof) / 2), (0.4, 0.45, roof - g), 6)
        # roller door and a personnel door
        if name == "wall_east":
            mb_box(we, (xx + out * 0.08, ay - 8.0, g + 4.6), (0.16, 9.0, 8.4), 4)
            mb_box(we, (xx + out * 0.12, ay - 8.0, g + 9.0), (0.3, 10.0, 0.7), 6)
            for k in range(12):
                mb_box(we, (xx + out * 0.17, ay - 8.0, g + 0.6 + k * 0.7), (0.05, 9.0, 0.06), 6)
            mb_box(we, (xx + out * 0.08, ay + 12.0, g + 1.9), (0.16, 1.4, 3.8 - 0.6), 4)
        else:
            mb_box(we, (xx + out * 0.08, ay + 6.0, g + 1.9), (0.16, 1.4, 3.2), 4)
        for yy in (-12.0, 4.0):
            for dy in (-1.2, 0.0, 1.2):
                mb_box(we, (xx + out * 0.07, ay + yy + dy, g + 15.5), (0.12, 0.9, 1.4), 5)
        we.finish(name, cm, part="exterior_kept", sharp=40)
    # roof, one object per bay (removable): cladding, skylights, equipment, trusses
    nb = int(round((x1 - x0) / bay))
    for i in range(nb):
        xa, xb = x0 + i * bay, x0 + (i + 1) * bay
        rf = MB()
        mb_box(rf, ((xa + xb) / 2, ay, roof - 0.12), (bay, y1 - y0 + 0.6, 0.24), 0)
        # standing seam ribs
        for yy in np.arange(y0 + 0.5, y1, 1.0):
            mb_box(rf, ((xa + xb) / 2, yy, roof + 0.03), (bay, 0.05, 0.1), 0)
        # skylight strips
        for yy in (-12.0, 12.0):
            mb_box(rf, ((xa + xb) / 2, ay + yy, roof + 0.2), (bay - 1.0, 2.0, 0.35), 1)
            mb_box(rf, ((xa + xb) / 2, ay + yy, roof + 0.1), (bay - 0.8, 2.2, 0.15), 2)
        # parapet
        for sy, yy in ((-1, y0 - 0.15), (1, y1 + 0.15)):
            mb_box(rf, ((xa + xb) / 2, yy, roof + 0.35), (bay, 0.3, 0.9), 2)
        if i == 0:
            mb_box(rf, (xa - 0.15, ay, roof + 0.35), (0.3, y1 - y0 + 0.6, 0.9), 2)
        if i == nb - 1:
            mb_box(rf, (xb + 0.15, ay, roof + 0.35), (0.3, y1 - y0 + 0.6, 0.9), 2)
        # roof equipment
        for _ in range(int(rng.integers(1, 4))):
            kind = rng.integers(0, 3)
            cx_, cy_ = rng.uniform(xa + 1.5, xb - 1.5), rng.uniform(y0 + 5, y1 - 5)
            if abs(cy_ - (ay + 12)) < 2.5 or abs(cy_ - (ay - 12)) < 2.5:
                cy_ += 4.0
            if kind == 0:
                mb_cyl(rf, (cx_, cy_, roof), (cx_, cy_, roof + 1.1), 0.45, 2, 20)
                mb_cyl(rf, (cx_, cy_, roof + 1.1), (cx_, cy_, roof + 1.6), 0.7, 3, 20, r1=0.1)
            elif kind == 1:
                mb_box(rf, (cx_, cy_, roof + 0.9), (2.4, 1.6, 1.6), 3)
                mb_box(rf, (cx_, cy_, roof + 1.8), (2.2, 1.4, 0.2), 2)
            else:
                mb_cyl(rf, (cx_, cy_, roof), (cx_, cy_, roof + 2.6), 0.18, 3, 12)
                mb_cyl(rf, (cx_, cy_, roof + 2.6), (cx_ + 1.2, cy_, roof + 2.6), 0.18, 3, 12)
        truss(rf, y0 + 0.7, y1 - 0.7, (xa + xb) / 2, roof - 0.25, 3.0, 3)
        rf.finish(f"roof_{i:02d}", [mats["roof"], mats["skylight"], mats["steel_dark"], mats["steel_structure"]],
                  part="exterior_removable", sharp=40)
    # exterior pipe rack and stair tower on the north side
    ex = MB()
    for x in np.arange(x0 + 8, x1 - 5, 8.0):
        mb_box(ex, (x, y1 + 3.0, g + 2.4), (0.3, 0.3, 4.8), 0)
        mb_box(ex, (x, y1 + 3.0, g + 4.7), (0.3, 3.0, 0.3), 0)
        for k, yy in enumerate((y1 + 1.9, y1 + 3.0, y1 + 4.1)):
            mb_box(ex, (x, yy, g + 5.0), (0.2, 0.2, 0.25), 1)
    for k, (yy, r_, zz) in enumerate(((y1 + 1.9, 0.25, g + 5.4), (y1 + 3.0, 0.35, g + 5.5), (y1 + 4.1, 0.2, g + 5.35))):
        mb_cyl(ex, (x0 + 6, yy, zz), (x1 - 3, yy, zz), r_, 1, 18)
    # exterior stair on the east end: treads, inclined stringers, rails and a landing at the door
    n_st, rise, run = 40, 0.18, 0.28
    xs_, ys0 = x1 + 1.6, y0 + 4.0
    for k in range(n_st):
        mb_box(ex, (xs_, ys0 + (k + 0.5) * run, g + rise * (k + 1)), (1.3, run, 0.05), 2)
    ang = math.atan2(rise, run)
    L_s = math.hypot(n_st * run, n_st * rise)
    for dx in (-0.7, 0.7):
        mb_box(ex, (xs_ + dx, ys0 + n_st * run / 2, g + rise * n_st / 2 + 0.05), (0.06, L_s, 0.28), 0, rot=_rot_x(ang))
        for k in range(0, n_st, 4):
            mb_box(ex, (xs_ + dx, ys0 + (k + 0.5) * run, g + rise * (k + 1) + 0.55), (0.04, 0.04, 1.0), 2)
        mb_box(ex, (xs_ + dx, ys0 + n_st * run / 2, g + rise * n_st / 2 + 1.05), (0.04, L_s, 0.04), 2, rot=_rot_x(ang))
    z_land = g + rise * n_st + 0.1
    mb_box(ex, (xs_, ys0 + n_st * run + 1.0, z_land), (1.7, 2.0, 0.1), 2)
    for k in range(4):
        mb_box(ex, (xs_ + (k % 2 * 2 - 1) * 0.8, ys0 + n_st * run + 0.2 + (k // 2) * 1.8, g + (z_land - g) / 2), (0.12, 0.12, z_land - g), 0)
    mb_box(ex, (x1 + 0.08, ys0 + n_st * run + 1.0, z_land + 1.1), (0.16, 1.3, 2.2), 4)
    ex.finish("hall_exterior_equipment", [mats["steel_structure"], mats["steel_dark"], mats["louvre"], mats["steel_dark"], mats["door"]], part="exterior_kept", sharp=40)


def build_train(lay, mats):
    ext = machine_extents(lay)
    ends = rotor_ends(lay, ext)
    units = {}
    for k in lay.order:
        if k == "hp" or k.startswith("lp"):
            emit_turbine(k, lay.xc[k], lay, mats, ends[k], units)
        else:
            emit_generator(k, lay.xc[k], lay, mats, ends[k])
    emit_bearings(lay, mats, ext, ends)
    emit_pedestal(lay, mats, ext)
    return units


def build(mats=None):
    """Turbine island. Returns {"paths": {...}, "points": {...}} and writes out/paths_turbine.json."""
    global LAY
    t0 = time.time()
    lay = make_layout()
    LAY = lay
    mats = make_mats(mats if mats is not None else C.materials())
    units = build_train(lay, mats)
    msrs = emit_msr(lay, mats)
    routes = emit_piping(lay, mats, units, msrs)
    cond = emit_condensers(lay, mats, units)
    det = emit_handoff_detail(lay, mats, cond)
    fw = emit_feedwater(lay, mats, cond, det, units)
    cw = emit_cw(lay, mats, cond, det)
    emit_hall(lay, mats)
    segs = assemble_paths(lay, units, routes, msrs, cond, det, fw, cw, routes["steam"])
    m2 = ["steam_valves", "hp_turbine", "crossunder", "msr", "crossover", "lp_turbine", "condenser_shell", "hotwell",
          "condensate_line", "feedwater_pumps", "hp_heaters", "feedwater_line"]
    m3 = ["cw_inlet_box", "condenser_tube_upstream", "condenser_tube", "cw_outlet_box"]
    segs = chain_segments(segs, m2)
    segs = chain_segments(segs, m3)
    segs["cw_outlet_box"][-1] = tuple(lay.conn["cw_return_exit"])
    segs["feedwater_line"][-1] = tuple(lay.conn["feedwater_exit"])
    segs["steam_valves"][0] = tuple(lay.conn["main_steam_entry"])
    segs["cw_inlet_box"][0] = tuple(lay.conn["cw_supply_entry"])
    order = m2[:]
    ordered = {k: segs[k] for k in order + m3}
    # write M3 liquid fate in the contract order
    pts = {"handoff_2": det["handoff_2"], "m3_start": det["m3_start"]}
    for k, v in lay.conn.items():
        pts[k] = (v.x, v.y, v.z)
    C.write_paths(MOD, ordered, pts)
    print(f"[turbine] built in {time.time() - t0:.1f} s")
    if "--dump-params" in C.ARGS:
        Q.dump()
    return {"paths": ordered, "points": pts, "lay": lay, "det": det, "cond": cond, "units": units, "msrs": msrs, "fw": fw}


# ---------------------------------------------------------------------------
# Standalone run: scene, lights, stills
# ---------------------------------------------------------------------------
def sky_world(preview=False):
    """Blue hour sky (palette plant.sky): gradient from the horizon band to the dark zenith, a low warm sun."""
    pal = C.PLANT["sky"]
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    n, ln = world.node_tree.nodes, world.node_tree.links
    bg = n["Background"]
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    ln.new(tc.outputs["Generated"], sep.inputs[0])
    mr = n.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.62
    ln.new(sep.outputs["Z"], mr.inputs["Value"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*hex_lin("#3A465B"), 1)
    e = ramp.color_ramp.elements.new(0.25)
    e.color = (*hex_lin(pal["horizon"]), 1)
    ramp.color_ramp.elements[2].position = 1.0
    ramp.color_ramp.elements[2].color = (*hex_lin(pal["zenith"]), 1)
    ln.new(mr.outputs["Result"], ramp.inputs["Fac"])
    ln.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.7
    return world


def add_sun(rot_to_sun_az=None, strength=4.0):
    sun = bpy.data.lights.new("sun", "SUN")
    s = C.PLANT["sun"]
    sun.color = hex_lin(s["color"])
    sun.energy = strength
    sun.angle = math.radians(1.2)
    ob = bpy.data.objects.new("sun", sun)
    bpy.context.scene.collection.objects.link(ob)
    az, el = math.radians(s["azimuth_deg"]), math.radians(s["elevation_deg"])
    to_sun = V3((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
    ob.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    return ob


def standalone_ground(lay):
    """Plain ground, apron and street for exterior stills (the site worker owns the real site)."""
    mats = {}
    g = lay.grade
    mb = MB()
    mb_box(mb, (lay.bx, lay.by, g - 0.5), (900, 900, 1.0), 0)
    mb.finish("standalone_ground", [C.materials()["ground"]], part="exterior_kept")
    ap = MB()
    mb_box(ap, (lay.bx, lay.by, g - 0.05), (lay.blen + 22, lay.bwid + 22, 0.1), 0)
    ap.finish("standalone_apron", [C.materials()["concrete"]], part="exterior_kept", sharp=40)
    rd = MB()
    mb_box(rd, (lay.bx, lay.y0 - 36, g + 0.01), (400, 9, 0.04), 0)
    for x in np.arange(lay.bx - 190, lay.bx + 190, 8.0):
        mb_box(rd, (x, lay.y0 - 36, g + 0.045), (3.0, 0.2, 0.02), 1)
    rd.finish("standalone_road", [C.materials()["road"], L3.principled("road_line", C.PLANT["exterior"]["road_line"], 0, 0.8)],
              part="exterior_kept", sharp=40)


def hide_removable():
    c = bpy.data.collections.get("turbine_exterior_removable")
    if c:
        c.hide_render = True
        c.hide_viewport = True


def look_cam(name, loc, tgt, lens, dof=None, fstop=4.0):
    cam = C.camera(name, loc, tgt, lens=lens)
    cam.data.sensor_fit = "VERTICAL"
    cam.data.sensor_height = 36.0
    if dof:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = dof
        cam.data.dof.aperture_fstop = fstop
    return cam


def path_overlay(pts, radius, t0, t1, name):
    """Thin emissive filament along a path (stills only), coloured on the plant heat cascade from t0 to t1 degC."""
    pts = np.array(pts, float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-4])
    pts = pts[keep]
    n = len(pts)
    chunks = 12
    for i in range(chunks):
        a, b = int(i * (n - 1) / chunks), int((i + 1) * (n - 1) / chunks) + 1
        if b - a < 2:
            continue
        mb = MB()
        mb_sweep(mb, pts[a:b], radius, 0, 10)
        t = t0 + (t1 - t0) * (i + 0.5) / chunks
        em = C.emission(f"{name}_{i}", "#FFFFFF", 1.0)
        em.node_tree.nodes["Emission"].inputs["Color"].default_value = (*C.temp_color_lin(t), 1)
        em.node_tree.nodes["Emission"].inputs["Strength"].default_value = 9.0
        mb.finish(f"{name}_{i}", [em], part="detail", smooth=True)


def pit_lights(lay, tgt, power=60000.0):
    L3.area_light("pit_top", (tgt.x, tgt.y, tgt.z + 30), tgt, 26.0, power, (0.92, 0.95, 1.0), 26.0)


def still_setup(name, R, preview):
    lay, det = R["lay"], R["det"]
    sc = bpy.context.scene
    ay, sz = lay.ax_y, lay.shaft_z
    exterior = name == "exterior"
    C.setup_still((2160, 2700), int(C.arg("--samples", 64 if preview else 128)), preview)
    if exterior:
        standalone_ground(lay)
        sc.world = sky_world()
        add_sun(strength=Q("sun_strength", 2.6, "sun lamp strength for the exterior still"))
        eye = lay.grade + 1.7
        cam = look_cam("cam", (lay.bx + 40, lay.y0 - 72, eye), (lay.bx - 8, lay.y0, eye), 24)
        cam.data.shift_y = 0.19  # architectural shift: keeps the verticals parallel
        # cool sky fill on the wall, warm lamp posts along the road
        L3.area_light("sky_fill", (lay.bx, lay.y0 - 110, 55.0), (lay.bx, lay.y0, 10.0), 160.0, 600000.0, (0.62, 0.74, 1.0), 70.0)
        lamp_mb = MB()
        for x in np.arange(lay.bx - 70, lay.bx + 100, 24.0):
            y = lay.y0 - 29.0
            mb_cyl(lamp_mb, (x, y, lay.grade), (x, y, lay.grade + 9.0), 0.13, 0, 10)
            mb_cyl(lamp_mb, (x, y, lay.grade + 9.0), (x, y + 1.6, lay.grade + 9.4), 0.07, 0, 8)
            mb_box(lamp_mb, (x, y + 1.7, lay.grade + 9.35), (0.9, 0.35, 0.12), 1)
            ld = bpy.data.lights.new("lamp", "SPOT")
            ld.energy, ld.spot_size, ld.spot_blend = 9000.0, math.radians(110), 0.8
            ld.color = hex_lin(C.PLANT["exterior"]["window_warm"])
            lo = bpy.data.objects.new("lamp", ld)
            sc.collection.objects.link(lo)
            lo.location = (x, y + 1.7, lay.grade + 9.2)
            lo.rotation_euler = (math.radians(0), 0, 0)
            L3.look_at(lo, (x, y + 1.7, lay.grade))
        lamp_mb.finish("lamp_posts", [C.materials()["steel_structure"], C.materials()["window_warm"]], part="exterior_kept", sharp=40)
        return cam
    hide_removable()
    xlp = lay.xc[lay.lps[0]]
    phi_n = cut_params()
    n_dir = V3((0.0, math.cos(phi_n), math.sin(phi_n)))
    segs = R["paths"]
    if name == "cutaway":
        tgt = V3((lay.bx - 2, ay + 2, 6.0))
        az = math.radians(-80.0)
        dist, el = 150.0, math.radians(52.0)
        loc = tgt + V3((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist
        cam = look_cam("cam", loc, tgt, 30)
        L3.light_rig(tgt, -80.0, 6.5, loc, gain=1.0)
        L3.area_light("top_soft", (lay.bx, ay, 70.0), (lay.bx, ay, 0.0), 90.0, 70000.0, (0.9, 0.94, 1.0), 40.0)
    elif name in ("hp_blades", "lp_last_stage"):
        key = "hp_turbine" if name == "hp_blades" else "lp_turbine"
        pts = np.array(segs[key])
        if "--no-path" not in C.ARGS:
            path_overlay(pts, 0.013 if name == "hp_blades" else 0.026, 281, 200 if name == "hp_blades" else 150, "path_" + name)
        if name == "hp_blades":
            P = V3(pts[int(len(pts) * 0.50)])
            loc = P + n_dir * 2.0 + V3((1.7, -1.2, 0.0))
            tgt = P + V3((-0.15, 0, 0.0))
            lens, scale = 50, 0.35
        else:
            P = V3(pts[-1])
            loc = P + V3((3.4, -4.6, 3.0))
            tgt = P + V3((-0.9, 0.2, 0.3))
            lens, scale = 40, 1.0
        cam = look_cam("cam", loc, tgt, lens)
        L3.light_rig(tgt, math.degrees(math.atan2(loc.y - tgt.y, loc.x - tgt.x)), scale, loc, gain=1.0)
        # warm bounce inside the opened casing so the shadow side keeps some detail
        k = scale * scale
        L3.area_light("casing_fill", P + V3((0.0, -1.2, -1.0)) * (scale * 3.0), P + V3((0, 0.4, 0.2)), 1.6 * scale * 3.0,
                      300.0 * k * 9.0, (1.0, 0.9, 0.78), 1.2 * scale * 3.0)
    elif name == "condenser_cut":
        tgt = V3((xlp + 2.0, lay.cd_ycut + 3.0, lay.bundle_top + 1.0))
        loc = V3((xlp - 2.0, lay.cd_ycut - 8.5, lay.bundle_top + 1.5))
        cam = look_cam("cam", loc, tgt, 22)
        L3.light_rig(tgt, math.degrees(math.atan2(loc.y - tgt.y, loc.x - tgt.x)), 0.5, loc, gain=0.55)
        L3.area_light("bundle_fill", loc + V3((-1.0, 1.0, 1.5)), tgt, 5.0, 700.0, (0.95, 0.97, 1.0), 3.0)
        pit_lights(lay, tgt, 12000.0)
    elif name == "handoff2":
        tgt = V3((det["x_h"] - 0.012, det["y_h"], det["z_h"] + 0.012))
        d = V3((0.55, -0.62, 0.55)).normalized() * 0.36
        loc = tgt + d
        cam = look_cam("cam", loc, tgt, 80, dof=d.length, fstop=6.0)
        L3.light_rig(tgt, math.degrees(math.atan2(d.y, d.x)), 0.018, loc, gain=1.0)
    elif name == "custom":  # debug camera: --cam x,y,z,tx,ty,tz,lens,rig_scale
        v = [float(t) for t in C.arg("--cam").split(",")]
        loc, tgt = V3(v[:3]), V3(v[3:6])
        cam = look_cam("cam", loc, tgt, v[6])
        L3.light_rig(tgt, math.degrees(math.atan2(loc.y - tgt.y, loc.x - tgt.x)), v[7], loc, gain=1.0)
        L3.area_light("top_soft", (tgt.x, tgt.y, tgt.z + 60), tgt, 60.0, 50000.0 * (v[7] / 6.5) ** 2, (0.9, 0.94, 1.0), 40.0)
    else:
        raise SystemExit("unknown still " + name)
    return cam


def main():
    name = C.arg("--still", "cutaway")
    preview = "--preview" in C.ARGS
    bpy.ops.wm.read_factory_settings(use_empty=True)
    R = build()
    if "--no-render" in C.ARGS:
        n_tri = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
        print(f"[turbine] built, no render ({n_tri} base polygons)")
        return
    still_setup(name, R, preview)
    out = C.arg("--out", os.path.join(ROOT, "out", "stills", f"turbine_{name}.png"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.context.scene.render.filepath = out
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[turbine] wrote {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__" or not os.environ.get("PWR_NO_MAIN"):
    if "--still" in C.ARGS or "--no-render" in C.ARGS:
        main()
