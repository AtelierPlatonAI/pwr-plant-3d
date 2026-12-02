"""Film v2 CFD moments (spec round 2): the real cells of the OpenFOAM meshes shown as an open corner (one quarter removed, facing the camera):
two half-planes A and B (dark glass panels carrying the cell edges), the wall surface mesh on the three remaining quarters, the equipment
shell as a ghost, then a colour front fills the cells (edges take a darker shade of the cell colour), then 3D streamline tubes coloured by speed,
then everything fades to 0. All functions are pure in (time, camera). Code and comments in English."""
import json
import math
import os

import numpy as np

import fx as FX
import film_fx as FF

MESH_COLOR = "#8FB3C9"
WIND = math.radians(20.0)
TOWER_AXIS = np.array([330.0, 170.0])
D_W = np.array([math.cos(WIND), math.sin(WIND), 0.0])           # downwind (x')
C_W = np.array([-math.sin(WIND), math.cos(WIND), 0.0])          # crosswind (y', normal of plane A)
R_TOWER = 62.0


def ss(x):
    return FX.smoothstep(x)


class Slice:
    """One half-plane: kept cells and edges, static arrays."""

    def __init__(self, path, field, keep_fn, lo=None, hi=None, alpha_fn=None, soft_fn=None):
        d = json.load(open(path))
        self.cells_total = d["cells_total"]
        V = np.array(d["vertices"], np.float32)
        faces = d["faces"]
        vals = np.array(d["fields"][field], np.float32)
        cent = np.array([V[f].mean(axis=0) for f in faces])
        keep = keep_fn(cent)
        self.keep_cell = keep
        self.V = V
        self.lo, self.hi = (lo, hi) if lo is not None else (float(np.percentile(vals, 1)), float(np.percentile(vals, 99)))
        u = np.clip((vals - self.lo) / (self.hi - self.lo), 0, 1)
        self.cell_rgb = FF.field_colors(u)
        self.cell_alpha = alpha_fn(vals, cent) if alpha_fn else np.ones(len(vals), np.float32)
        if soft_fn is not None:
            self.cell_alpha = (self.cell_alpha * soft_fn(cent)).astype(np.float32)
        tris, tcell = [], []
        for ci, f in enumerate(faces):
            if not keep[ci]:
                continue
            for k in range(1, len(f) - 1):
                tris.append((f[0], f[k], f[k + 1]))
                tcell.append(ci)
        self.T = np.array(tris, np.int32)
        self.T_cell = np.array(tcell, np.int32)
        # edge -> a cell that owns it (the colour of the edge after the front)
        owner = {}
        for ci, f in enumerate(faces):
            if not keep[ci]:
                continue
            n = len(f)
            for k in range(n):
                a, b = f[k], f[(k + 1) % n]
                owner.setdefault((a, b) if a < b else (b, a), ci)
        E_all = np.array(d["edges"], np.int32)
        ek = [(a, b) if a < b else (b, a) for a, b in E_all]
        oc = np.array([owner.get(k, -1) for k in ek])
        m = oc >= 0
        self.E = E_all[m]
        self.E_cell = oc[m]
        self.a, self.b = V[self.E[:, 0]], V[self.E[:, 1]]
        self.mid = 0.5 * (self.a + self.b)
        self.len = np.linalg.norm(self.b - self.a, axis=1)
        self.tri_c = V[self.T].mean(axis=1)
        self.soft_t = soft_fn(self.tri_c).astype(np.float32) if soft_fn is not None else np.ones(len(self.T), np.float32)
        self.soft_e = soft_fn(self.mid).astype(np.float32) if soft_fn is not None else np.ones(len(self.E), np.float32)


class WallEdges:
    def __init__(self, path, remove_fn):
        d = json.load(open(path))
        V = np.array(d["vertices"], np.float32)
        E = np.array(d["edges"], np.int32)
        mid = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
        keep = ~remove_fn(mid)
        self.E = E[keep]
        self.a, self.b = V[self.E[:, 0]], V[self.E[:, 1]]
        self.mid = 0.5 * (self.a + self.b)
        self.len = np.linalg.norm(self.b - self.a, axis=1)
        self.cells_total = d["cells_total"]


def quads(a, b, cam, lens, px, lift):
    """Camera-facing quads for edges a->b: returns verts, tris."""
    mid = 0.5 * (a + b)
    view = mid - cam[None, :]
    side = np.cross(b - a, view)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    wpx = float(np.linalg.norm(mid.mean(axis=0) - cam)) * (FX.SENSOR_H / 2.0 / lens) / (FX.FRAME_H / 2.0)
    hw = 0.5 * px * wpx
    if lift:
        vd = cam[None, :] - mid
        vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-9)
        a = a + vd * lift
        b = b + vd * lift
    q = np.stack([a - side * hw, a + side * hw, b + side * hw, b - side * hw], axis=1)
    m = len(a)
    base = (np.arange(m) * 4)[:, None]
    F = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]).astype(np.int32)
    return q.reshape(-1, 3), F


class StreamTubes:
    """Streamlines as thin 3D tubes coloured by local speed, with light pulses moving along at the (scaled) real speed."""

    def __init__(self, path, lo, hi, n_pts=70, sides=6, max_lines=None, tag="v"):
        d = json.load(open(path))
        self.lines = []
        for ln in d["lines"][:max_lines]:
            P = np.array(ln["points"], float)
            if len(P) < 4:
                continue
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            if s[-1] < 1e-6:
                continue
            ss_ = np.linspace(0, s[-1], n_pts)
            Q = np.stack([np.interp(ss_, s, P[:, k]) for k in range(3)], axis=1)
            sp = np.array(ln.get("speed", [1.0] * len(P)), float)
            spq = np.interp(ss_, s, sp[: len(s)]) if len(sp) >= len(s) else np.full(n_pts, float(np.mean(sp)))
            self.lines.append((Q, ss_, spq))
        self.n_pts, self.sides = n_pts, sides
        self.lo, self.hi = lo, hi
        mat = FX.emission_attr_material(f"v2_streams_{tag}", 1.6)
        self.ob = FX.new_object(f"v2_streams_{tag}", FX.fx_collection(), mat)
        ang = np.arange(sides) * 2 * np.pi / sides
        self.cs = np.stack([np.cos(ang), np.sin(ang)], 1)
        # static frames
        Q = np.array([l[0] for l in self.lines])                                   # (L, N, 3)
        T = np.gradient(Q, axis=1)
        T /= np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)
        ref = np.where(np.abs(T[..., 2:3]) < 0.9, np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
        N1 = np.cross(T, ref)
        N1 /= np.maximum(np.linalg.norm(N1, axis=2, keepdims=True), 1e-12)
        N2 = np.cross(T, N1)
        self.Q, self.N1, self.N2 = Q, N1, N2
        self.S = np.array([l[1] for l in self.lines])
        sp = np.array([l[2] for l in self.lines])
        if float(np.ptp(sp)) > 1e-6 and hi > 1.0:
            p5, p95 = np.percentile(sp, [5, 95])                      # streamlines span the whole palette: slow teal, fast cream
            u = np.clip((sp.reshape(-1) - p5) / max(p95 - p5, 1e-6), 0, 1)
        else:
            u = np.clip((sp.reshape(-1) - lo) / (hi - lo), 0, 1) ** 0.7
        self.base_rgb = FF.field_colors(u).reshape(sp.shape + (3,))
        Lc = len(self.lines)
        idx = np.arange(Lc * n_pts * sides).reshape(Lc, n_pts, sides)
        a = idx[:, :-1, :]
        b = idx[:, :-1, :][:, :, np.arange(sides) * 0 + (np.arange(sides) + 1) % sides]
        a2 = idx[:, 1:, :]
        b2 = idx[:, 1:, :][:, :, (np.arange(sides) + 1) % sides]
        self.F = np.concatenate([np.stack([a, b, b2], -1).reshape(-1, 3), np.stack([a, b2, a2], -1).reshape(-1, 3)]).astype(np.int32)
        self.mean_speed = np.array([float(np.mean(l[2])) for l in self.lines])

    def update(self, t, radius, grow, speed_scale, period, brightness_fn):
        """radius: tube radius (m); grow 0..1 scales it (to 0: nothing left); brightness_fn(points) -> per-line-point multiplier (inside the removed quarter 0.6)."""
        if grow <= 0.004:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        Lc, n, sd = len(self.lines), self.n_pts, self.sides
        r = radius * grow
        V = (self.Q[:, :, None, :] + r * (self.cs[None, None, :, 0:1] * self.N1[:, :, None, :] + self.cs[None, None, :, 1:2] * self.N2[:, :, None, :]))
        ph = ((self.S - speed_scale * self.mean_speed[:, None] * t) / period) % 1.0
        pulse = np.exp(-((ph - 0.5) * 5.0) ** 2) * 0.9
        bright = (0.55 + pulse) * brightness_fn(self.Q)
        col = self.base_rgb * bright[..., None]
        C4 = np.broadcast_to(np.concatenate([col, np.ones(col.shape[:2] + (1,))], axis=2)[:, :, None, :], (Lc, n, sd, 4))
        FX.set_mesh(self.ob, V.reshape(-1, 3), self.F, {"col": (C4.reshape(-1, 4), "FLOAT_COLOR")}, smooth=True)


class CFDScene:
    def __init__(self, F, zone):
        A = F.A
        self.F, self.zone = F, zone
        md = os.path.join(A.ROOT, "out", "mesh")
        col = FX.fx_collection()
        if zone == "vessel":
            field = "U_mag"
            keepA = lambda c: c[:, 0] > 0.0
            keepB = lambda c: c[:, 1] < 0.0
            rem = lambda m: (m[:, 0] > 0.0) & (m[:, 1] < 0.0)
            self.SA = Slice(os.path.join(md, "vessel_slice.json"), field, keepA)
            lo, hi = 0.0, self.SA.hi
            self.SB = Slice(os.path.join(md, "vessel_slice_b.json"), field, keepB, lo, hi)
            self.SA = Slice(os.path.join(md, "vessel_slice.json"), field, keepA, lo, hi)
            self.W = WallEdges(os.path.join(md, "vessel_wall.json"), rem)
            self.L0 = 0.30
            self.px = 2.7
            self.stream = StreamTubes(os.path.join(A.ROOT, "data", "primary", "streamlines.json"), lo, hi, tag="vessel")
            self.removed = lambda P: (P[:, 0] > 0.0) & (P[:, 1] < 0.0)
            self.lift, self.rad_stream, self.speed_scale, self.period = 0.010, 0.012, 0.6, 1.6
            self.axis0 = np.zeros(3)
        else:
            field = "T_c"
            ax = np.array([TOWER_AXIS[0], TOWER_AXIS[1], 0.0])

            def loc(c):
                d = c - ax
                return d @ D_W, d @ C_W, c[:, 2] if c.ndim == 2 else c[2]

            def keepA(c):
                # plane A: the tower region (about 1.4 radii) and the plume, which fades radially from the tower top (no hard rectangle)
                xp, yp, z = loc(c)
                near = np.hypot(xp, yp) < 1.4 * R_TOWER
                plume = (z >= 150.0) & (xp >= -0.2 * R_TOWER) & (np.hypot(xp, z - 175.0) < 3.2 * R_TOWER)
                return (near & (z < 168.0)) | plume

            def keepB(c):
                xp, yp, z = loc(c)
                return (yp < 0) & (np.hypot(xp, yp) < 1.4 * R_TOWER) & (z < 168.0)

            def alphaA(vals, cent):
                xp, yp, z = loc(cent)
                tmp = np.clip((vals - 15.3) / 1.7, 0, 1)
                a = 0.35 + 0.65 * tmp * tmp * (3 - 2 * tmp)
                r = np.hypot(xp, z - 175.0)
                out = (z >= 150.0) & (np.hypot(xp, yp) >= 1.4 * R_TOWER)
                soft = np.where(out, np.exp(-(np.maximum(r - 0.9 * R_TOWER, 0.0) / (1.5 * R_TOWER)) ** 2), 1.0)
                return (a * soft).astype(np.float32)
            def soft(c):
                """Soft edges of the planes: radial fade to 0 at 1.4 tower radii, vertical fade at the top, the plume fades radially from the tower top."""
                xp, yp, z = loc(c)
                r = np.hypot(xp, yp)
                ss_ = lambda x: (lambda y: y * y * (3 - 2 * y))(np.clip(x, 0.0, 1.0))
                w_near = (1.0 - ss_((r - 0.6 * R_TOWER) / (0.8 * R_TOWER))) * (1.0 - ss_((z - 148.0) / 22.0))
                w_plume = np.exp(-(np.maximum(np.hypot(xp, z - 175.0) - 0.9 * R_TOWER, 0.0) / (1.5 * R_TOWER)) ** 2) * ss_((z - 150.0) / 22.0) * (xp > -0.2 * R_TOWER)
                return np.maximum(w_near, w_plume)
            rem = lambda m: (((m - ax) @ D_W) < 0) & (((m - ax) @ C_W) < 0)
            self.SA = Slice(os.path.join(md, "tower_slice.json"), field, keepA, 12.0, 34.0, alphaA, soft)
            self.SB = Slice(os.path.join(md, "tower_slice_b.json"), field, keepB, 12.0, 34.0, alphaA, lambda c: soft(c) * (1.0 - np.asarray(0.0 * c[:, 2])))
            self.W = WallEdges(os.path.join(md, "tower_wall.json"), rem)
            self.L0 = 22.0
            self.px = 2.7
            self.stream = StreamTubes(os.path.join(A.ROOT, "out", "cfd_tower", "streamlines.json"), 0.0, 8.0, tag="tower")
            self.removed = lambda P: (((P - ax) @ D_W) < 0) & (((P - ax) @ C_W) < 0)
            self.lift, self.rad_stream, self.speed_scale, self.period = 0.5, 0.45, 5.0, 60.0
            self.axis0 = ax
        self.cells_total = self.SA.cells_total
        mk = lambda nm, st: FX.Layer(f"v2_cfd_{zone}_{nm}", strength=st, col=col, blended=False)
        self.panelA, self.panelB = mk("panelA", 1.0), mk("panelB", 1.0)
        self.fieldA, self.fieldB = mk("fieldA", 1.0), mk("fieldB", 1.0)
        self.edgesA, self.edgesB = mk("edgesA", 1.6), mk("edgesB", 1.6)
        self.wall = mk("wall", 1.4)
        self.cells_total_label = self.cells_total


def _edge_alpha(S, cam, zone, L0, front, sweep_axis_lo, sweep_axis_hi, base, lead_boost):
    """Opacity of edges: size falloff (big far cells fade out), distance falloff, drawing front with a bright leading edge."""
    z = S.mid[:, 2]
    span = sweep_axis_hi - sweep_axis_lo
    fr = sweep_axis_lo + span * front
    vis = np.clip((fr - z) / (0.015 * span + 1e-9), 0, 1)
    lead = np.exp(-(((fr - z) / (0.05 * span)) ** 2)) * (front < 0.999)
    size = 1.0 / (1.0 + (S.len / L0) ** 2)
    dist = np.linalg.norm(S.mid - cam[None, :], axis=1)
    dmed = float(np.median(dist))
    fd = np.clip(1.25 - 0.6 * (dist / dmed - 1.0), 0.25, 1.0)
    return np.clip(base * vis * size * fd * (0.7 + lead_boost * lead), 0, 1), lead


def draw_cfd(F, rec, fx, cam):
    zone = fx["zone"]
    if zone not in F.cfd:
        F.cfd[zone] = CFDScene(F, zone)
    S = F.cfd[zone]
    lens = rec["lens"]
    t8 = fx["tt"] / (fx["dur"] / 8.0)                       # the choreography is written for 8 s
    g = 1.0 - ss((t8 - 7.0) / 1.0)                          # everything to 0 at the end
    s_wall = ss((t8 - 0.6) / 1.8)
    s_pl = ss((t8 - 1.2) / 2.0)
    s_col = ss((t8 - 3.0) / 1.6)
    g_str = ss((t8 - 4.2) / 0.7) * g
    cam = np.asarray(cam, float)
    z_lo = float(min(S.SA.V[:, 2].min(), S.W.a[:, 2].min()))
    z_hi = float(max(S.SA.V[:, 2].max(), S.W.a[:, 2].max()))
    if zone == "tower":
        z_hi = 168.0
    base_col = FX.lin(MESH_COLOR)
    # wall mesh
    aw, lead_w = _edge_alpha(S.W, cam, zone, S.L0 * 2.0, s_wall, z_lo, z_hi, 0.45 * g, 1.2)
    k = aw > 0.012
    if k.any() and g > 0.004:
        V, Fq = quads(S.W.a[k], S.W.b[k], cam, lens, S.px, 0.0)
        m = int(k.sum())
        c = base_col[None, :] * (1 - lead_w[k, None]) + FX.lin("#E3F1FF")[None, :] * lead_w[k, None]
        S.wall.fill(V, Fq, np.repeat(np.c_[c, np.ones(m)], 4, axis=0), np.repeat(aw[k], 4), smooth=False)
    else:
        S.wall.hide()
    for sl, panel, fieldl, edgel in ((S.SA, S.panelA, S.fieldA, S.edgesA), (S.SB, S.panelB, S.fieldB, S.edgesB)):
        # dark glass panel behind the cells
        if g > 0.004 and s_pl > 0.003:
            fr = z_lo + (z_hi - z_lo) * s_pl
            tz = sl.tri_c[:, 2]
            al = np.clip((fr - tz) / (0.03 * (z_hi - z_lo)), 0, 1) * 0.72 * g * sl.soft_t
            kt = al > 0.01
            Vt = sl.V[sl.T[kt]].reshape(-1, 3)
            Ft = np.arange(len(Vt), dtype=np.int32).reshape(-1, 3)
            panel.fill(Vt, Ft, np.tile([0.012, 0.02, 0.03, 1.0], (len(Vt), 1)), np.repeat(al[kt], 3), smooth=False)
        else:
            panel.hide()
        # field cells: a colour front sweeps the same way
        if s_col > 0.003 and g > 0.004:
            fr = z_lo + (z_hi - z_lo) * s_col
            tz = sl.tri_c[:, 2]
            al = np.clip((fr - tz) / (0.05 * (z_hi - z_lo)), 0, 1) * g * sl.cell_alpha[sl.T_cell]
            kt = al > 0.01
            Vt = sl.V[sl.T[kt]].reshape(-1, 3)
            if S.lift:
                vd = cam[None, :] - Vt
                vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-9)
                Vt = Vt + vd * (S.lift * 0.5)
            Ft = np.arange(len(Vt), dtype=np.int32).reshape(-1, 3)
            col = np.repeat(sl.cell_rgb[sl.T_cell[kt]], 3, axis=0)
            fieldl.fill(Vt, Ft, np.c_[col, np.ones(len(col))], np.repeat(al[kt], 3), smooth=False)
        else:
            fieldl.hide()
        # edges: blue-grey while drawing, then a darker shade of the cell colour
        if s_pl > 0.003 and g > 0.004:
            ae, lead = _edge_alpha(sl, cam, zone, S.L0, s_pl, z_lo, z_hi, 0.9 * g, 1.4)
            ae = ae * sl.soft_e
            kk = ae > 0.012
            if kk.any():
                V, Fq = quads(sl.a[kk], sl.b[kk], cam, lens, S.px, S.lift)
                m = int(kk.sum())
                fr = z_lo + (z_hi - z_lo) * s_col
                w = np.clip((fr - sl.mid[kk, 2]) / (0.05 * (z_hi - z_lo)), 0, 1)[:, None]
                cc = sl.cell_rgb[sl.E_cell[kk]] * 0.55
                c = (base_col[None, :] * (1 - lead[kk, None]) + FX.lin("#E3F1FF")[None, :] * lead[kk, None]) * (1 - w) + cc * w
                edgel.fill(V, Fq, np.repeat(np.c_[c, np.ones(m)], 4, axis=0), np.repeat(ae[kk], 4), smooth=False)
            else:
                edgel.hide()
        else:
            edgel.hide()
    # streamlines
    S.stream.update(rec["t"], S.rad_stream, g_str, S.speed_scale, S.period, lambda P: np.where(S.removed(P.reshape(-1, 3)).reshape(P.shape[:-1]), 0.6, 1.0))
    # the hero inside the slice
    F.draw_heroes(rec, cam, only=(fx.get("hero_id", "m1" if zone == "vessel" else "m3"),), scale_k=0.0062, cap=False)
