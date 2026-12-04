"""Film v3: hand-built close-ups drawn by animate.py (tube wall relays 1 and 2, boiling on the tube bundle).

Everything is a pure function of the frame record (rec["fx"]["st"] comes from flow.FlowTimeline): no state between frames.
Spec: R1 (crowd and hero flow together, the camera follows the flow), R2 (crowd strictly inside its volume), R5 (heat = molecular agitation, the
wall is a solid section with a warm-to-cold gradient and a vibrating lattice of metal atoms, a front crosses it), R6 (labels with leaders: drawn by
compose.py), section 4 (regions tinted 8 to 12 %) and section 3 (boiling). Code and comments in English.
"""
import math

import bpy
import numpy as np

import common as C
import flow as FL
import fx as FX

SMOOTH = FX.smoothstep
WASH_COLORS = {"primary": "#F08A4B", "secondary": "#E9C46A", "cooling": "#5BC0C8", "steam": "#DCE6EE"}


def link_recv(A, ob):
    for rc in (A.ST["recv_all"], A.ST["recv"]["nuclear"]):
        if ob.name not in rc.objects:
            rc.objects.link(ob)


def wrap(x, w):
    """Wrap x into [-w, w)."""
    return (x + w) % (2.0 * w) - w


class PlaneCrowd:
    """Crowd of a close-up: persistent positions (w, n) in the cut plane frame, flowing along the tube axis with the scene speed times (1 + eps)."""

    def __init__(self, tag, wn, z0, dwall, seed, lum=0.5, tint=None, eps=None):
        self.n = len(wn)
        self.wn, self.z0, self.dwall = np.asarray(wn, float), np.asarray(z0, float), np.asarray(dwall, float)
        self.par = FL.Particles(max(self.n, 1), seed)
        if eps is not None:                    # molecules of one lane share their speed, so that they never overlap (lane spacing >= molecule spacing)
            self.par.eps = np.asarray(eps, float)
        self.lum, self.tint = lum, tint
        self.ob = FX.new_object(f"crowd_{tag}", FX.fx_collection(), FX.molecule_material(f"h2o_crowd_{tag}", emit=0.55, rough=0.55))

    def world(self, lay, tt, v0, zc, zc0, cf, W, a_far, a_near, ph, R_h, d0=0.004):
        """Centres (n, 3), the in-window mask and the per-molecule agitation level."""
        par, idx = self.par, np.arange(self.n)
        a_i = a_far + (a_near - a_far) * np.exp(-self.dwall / d0)
        amp = FL.agit_amp(a_i) * 2.0 * R_h
        dz = wrap(self.z0 - zc0 + (1.0 + par.eps[idx] - cf) * v0 * tt, W)
        dphi, rf = FL.wander(par, idx, tt)
        wn = self.wn + 0.12 * R_h * np.stack([np.sin(dphi * 3.0), np.cos(dphi * 3.0)], axis=1)
        jg = FL.jiggle(par.jph[idx], ph, amp)
        P = lay["base"] + lay["w"] * wn[:, 0:1] + lay["n"] * wn[:, 1:2] + lay["ax"] * (zc + dz)[:, None] + jg
        self.last_jg = jg
        return P, dz, a_i

    def draw(self, P, mask, R_c, pt, fade, scale=None):
        ii = np.nonzero(mask)[0]
        if len(ii) == 0 or fade <= 0.004:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        par = self.par
        sc = np.full(len(ii), 1.0) if scale is None else np.asarray(scale)[ii]
        R = FX.rodrigues(par.axes[ii], par.ang0[ii] + par.spin[ii] * 0.9 * pt)
        V, F, Cc = FX.molecule_mesh(P[ii], R_c * par.size[ii] * fade * sc, R, self.lum, subdiv=2, sides=8, tint=self.tint)
        FX.set_mesh(self.ob, V, F, {"col": (Cc, "FLOAT_COLOR")})


def dart(rng, n, sampler, accept, min_dist):
    """Blue noise points: sampler(k) -> candidate (k, 2), accept(q) -> bool mask, min spacing min_dist."""
    pts = np.zeros((0, 2))
    for _ in range(60):
        q = sampler(max(4 * n, 600))
        q = q[accept(q)]
        for p in q:
            if len(pts) >= n:
                break
            if len(pts) == 0 or np.min(np.sum((pts - p) ** 2, axis=1)) > min_dist ** 2:
                pts = np.vstack([pts, p])
        if len(pts) >= n:
            break
    return pts


def chains(rng, q, dz_mean, z_lo=-0.09, z_hi=0.11):
    """Repeat every lane (w, n) along the tube axis: z positions spaced by about dz_mean (a lane shares one speed offset)."""
    out_q, out_z, out_e = [], [], []
    for lane, p in enumerate(q):
        dz = dz_mean * rng.uniform(0.85, 1.25)
        z = z_lo + rng.uniform(0.0, dz)
        e = rng.uniform(-FL.SPREAD, FL.SPREAD)
        while z < z_hi:
            out_q.append(p)
            out_z.append(z)
            out_e.append(e)
            z += dz
    return np.array(out_q), np.array(out_z), np.array(out_e)


class FlowScene:
    """One tube close-up. which: 1 relay 1 (primary inside, secondary outside), 2 relay 2 (cooling water inside, steam outside), 3 boiling."""

    def __init__(self, F, which):
        self.F, self.which = F, which
        A = F.A
        self.lay = lay = FL.flow_layout(which, F.TR)
        r_o, r_i, pitch = lay["r_o"], lay["r_i"], lay["pitch"]
        R, Rc = lay["R"], lay["Rc"]
        col = F.col
        self.obs = []
        steel = bpy.data.materials.get("v3_steel")
        if steel is None:
            steel = bpy.data.materials.new("v3_steel")
            steel.use_nodes = True
            bsdf = steel.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Base Color"].default_value = (0.07, 0.08, 0.10, 1.0)
            bsdf.inputs["Metallic"].default_value = 0.6
            bsdf.inputs["Roughness"].default_value = 0.5
        from film_fx import ghost_material
        dark = bpy.data.materials.get("v2_ghost_dark") or ghost_material("v2_ghost_dark", 0.35, 0.03, 0.30, "#4A5866")
        P = lambda w_, n_, z_: FL.lay_P(lay, w_, n_, z_)
        # tubes: the central one cut lengthwise (steel, its wall is drawn by the wall section), neighbours and back rows as dark ghosts
        for k in lay["ks"]:
            if k == 0:
                (sv, sf), _ = FX.half_tube(P(0.0, 0, 0), lay["w"], lay["n"], lay["ax"], r_i, r_o, lay["L"])
                o = FX.new_object(f"v3_tube_{which}_0", col, steel, shadow=True)
                FX.set_mesh(o, sv, sf)
            else:
                (sv, sf), _ = FX.half_tube(P(k * pitch, 0, 0), lay["w"], lay["n"], lay["ax"], r_i, r_o, lay["L"], back_only=False)
                o = FX.new_object(f"v3_tube_{which}_{k}", col, dark)
                FX.set_mesh(o, sv, sf)
            self.obs.append(o)
        for row, nn in ((1, pitch * 0.866),):
            for k in range(-3, 3):
                wk = (k + (0.5 if row % 2 else 0.0)) * pitch
                (sv, sf), _ = FX.half_tube(P(wk, nn, 0), lay["w"], lay["n"], lay["ax"], r_i, r_o, lay["L"], back_only=False)
                o = FX.new_object("v3_tube_back", col, dark)
                FX.set_mesh(o, sv, sf)
                self.obs.append(o)
        for ob in self.obs:
            link_recv(A, ob)
        self.wall_mat = FX.emission_attr_material("v3_wall", 0.8)
        self.wall = FX.new_object("v3_wall", col, self.wall_mat)
        self.lat = FX.new_object("v3_lattice", col, FX.molecule_material("v3_lattice", emit=0.3, rough=0.35))
        for ob in (self.wall, self.lat):
            link_recv(A, ob)
        self.wash = {k: FX.Layer(f"v3_wash_{k}", strength=0.5, col=col) for k in ("in", "out", "film")}
        self.bub = FX.Layer("v3_bubbles", strength=3.0, col=col)
        self.bubmol = FX.new_object("crowd_bubble_mol", FX.fx_collection(), FX.molecule_material("h2o_bubble_mol", emit=0.27, rough=0.55))
        rng = np.random.default_rng(10 + which)
        ex = FL.H2O_EXT * Rc * 1.06
        amp_max = 0.3 * 2.0 * R
        mg = ex + amp_max + 0.12 * R
        # inside the tube: half disc behind the cut plane, strictly inside the inner wall
        r_max = r_i - mg
        n_in = {1: 40, 2: 40, 3: 40}[which]
        if n_in:
            def samp(k):
                rr = r_max * np.sqrt(rng.random(k))
                th = rng.random(k) * math.pi
                return np.stack([rr * np.cos(th), rr * np.sin(th)], axis=1)
            q = dart(rng, n_in, samp, lambda q: q[:, 1] > Rc * 1.3, Rc * 2.7)
            q, z0, e0 = chains(rng, q, 0.017)
            self.inside = PlaneCrowd(f"in{which}", q, z0, r_i - np.hypot(q[:, 0], q[:, 1]), 2, lum=0.5, eps=e0)
        else:
            self.inside = None
        # outside: between the tubes, behind the cut plane, never in a tube footprint (all rows) with the molecule extent
        cent = [(k * pitch, 0.0) for k in lay["ks"]] + [((k + (0.5 if row % 2 else 0.0)) * pitch, nn) for row, nn in ((1, pitch * 0.866),) for k in range(-3, 3)]
        cent = np.array(cent)
        w_lo, w_hi = -0.95 * pitch, 1.9 * pitch
        if which == 2:
            w_lo, w_hi = -1.9 * pitch, 0.95 * pitch

        def acc_out(q):
            ok = (q[:, 1] > Rc * 1.3) & (q[:, 1] < 0.040)
            for c in cent:
                ok &= np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) > r_o + mg
            return ok
        n_out = {1: 170, 2: 70, 3: 190}[which]
        q = dart(rng, n_out, lambda k: np.stack([rng.uniform(w_lo, w_hi, k), rng.uniform(0.0, 0.040, k)], axis=1), acc_out, Rc * (3.4 if which != 2 else 5.5))
        z0 = rng.uniform(-0.09, 0.11, len(q))
        self.cent = cent
        self.outside = PlaneCrowd(f"out{which}", q, z0, np.maximum(np.hypot(q[:, 0], q[:, 1]) - r_o, 0.0), 4, lum=0.5)
        if which == 2:        # liquid film on the outer wall of the central tube: a dense thin layer of cold molecules
            s = lay["side"]

            def samp_f(k):
                d = rng.uniform(1.8 * Rc, 4.2 * Rc, k)
                th = rng.uniform(0.08, 1.2, k)
                return np.stack([s * (r_o + d) * np.cos(th), (r_o + d) * np.sin(th)], axis=1)
            q = dart(rng, 48, samp_f, lambda q: np.ones(len(q), bool), Rc * 3.2)
            z0 = rng.uniform(-0.09, 0.11, len(q))
            self.film = PlaneCrowd("film2", q, z0, np.zeros(len(q)), 6, lum=0.5, tint=np.array([0.7, 0.88, 1.0], np.float32))
        else:
            self.film = None
        # boiling bubbles: sites on the tube surfaces (flow frame), growth then detachment and rise at 1.15 x the flow speed
        if which == 3:
            nb = 14
            combos = [(0, 1), (1, -1), (1, 1), (0, -1), (2, -1), (-1, 1)]
            self.sites = []
            for i in range(nb):
                k, side_ = combos[i % len(combos)]
                self.sites.append(dict(k=k, side=side_, z=rng.uniform(-0.03, 0.05), t0=rng.uniform(-6, 5.0), per=rng.uniform(3.6, 5.2), rmax=rng.uniform(0.0012, 0.0026)))
            self.bm_off = rng.uniform(-0.55, 0.55, (nb + 1, 4, 2))          # molecules inside a bubble (offsets in bubble radii)
            self.bm_par = FL.Particles(nb * 4 + 4, 12)

    # ------------------------------------------------------------------
    def show(self, on):
        for ob in self.obs + [self.wall, self.lat, self.bubmol]:
            ob.hide_render = not on
        for lay in self.wash.values():
            lay.hide()
        self.bub.hide()
        for c in (self.inside, self.outside, self.film):
            if c is not None:
                c.ob.hide_render = not on

    def frame(self, rec, fx, cam):
        F, which, lay = self.F, self.which, self.lay
        st = fx["st"]
        tt, fade = fx["tt"], st["fade"]
        v0, cf = st["v0"], st["cf"]
        R, Rc = lay["R"], lay["Rc"]
        self.show(True)
        self.lens = rec["lens"]
        zc0 = float(fx.get("zc0", 0.004))
        zc = zc0 + cf * v0 * tt
        fh = np.linalg.norm(cam - np.array(rec["tgt"])) * 36.0 / rec["lens"]
        W = max(0.62 * fh, 0.04)
        h_old_pos, h_new_pos = self.hero_paths(tt, zc0, v0)
        if which == 3:
            hero_main = h_new_pos
            bub = self.bubbles(tt, zc0, v0)
        else:
            hero_main = h_new_pos if which == 1 else h_old_pos            # the hero on the outside is the one the shot is about for the line of sight tests
            bub = []
        self.snap = dict(sets=[], h_old=h_old_pos, h_new=h_new_pos)          # read by the checks (video_checks.py)
        # inside crowd (relays only)
        if self.inside is not None:
            P, dz, a_i = self.inside.world(lay, tt, v0, zc, zc0, cf, W, st["in_far"][0], st["in_near"][0], st["in_far"][1], R)
            focus = h_old_pos if which == 1 else h_new_pos
            keep = FL.clear_line(P, cam, focus, R * 4.6) & (np.abs(dz) < W * 0.98)
            self.inside.draw(P, keep, Rc, st["in_far"][2], fade)
            self.snap["sets"].append(dict(name="inside", P=P, jg=self.inside.last_jg, keep=keep, hero="old" if which == 1 else "new"))
        # outside crowd
        P, dz, a_i = self.outside.world(lay, tt, v0, zc, zc0, cf, W, st["out_far"][0], st["out_near"][0], st["out_far"][1], R)
        keep = (np.abs(dz) < W * 0.98) & FL.clear_line(P, cam, hero_main, R * 4.6)
        scale = None
        if which == 3:
            z_world = (P - lay["base"]) @ lay["ax"]
            above = FL.smoothstep((z_world - (zc0 + fx.get("zb_rel", 0.012))) / 0.008)
            surv = (np.arange(self.outside.n) % 3 == 0)
            scale = np.where(surv, 1.0, 1.0 - above)
            keep &= scale > 0.05
            for (bw, bz, br, bvis) in bub:                       # no liquid molecule inside a bubble
                pw = (P - lay["base"]) @ lay["w"]
                pz = (P - lay["base"]) @ lay["ax"]
                keep &= np.hypot(pw - bw, pz - bz) > br * 1.05 + Rc * FL.H2O_EXT * 0.8
        self.outside.draw(P, keep, Rc, st["out_far"][2], fade, scale)
        self.snap["sets"].append(dict(name="outside", P=P, jg=self.outside.last_jg, keep=keep, hero="new" if which != 2 else "old"))
        if self.film is not None:
            fv = SMOOTH((tt - 1.6) / 1.6)
            P, dz, a_i = self.film.world(lay, tt, v0, zc, zc0, cf, W, st["m_old"][0] * 0.4, st["m_old"][0] * 0.4, st["m_old"][1], R)
            keep = (np.abs(dz) < W * 0.98) & FL.clear_line(P, cam, h_old_pos, R * 4.6)
            self.film.draw(P, keep, Rc, st["m_old"][2], fade * fv)
        # heroes
        ring_new = 0.9 * st["born"] * (1 - SMOOTH((tt - 4.6) / 0.6))
        if which == 1:
            self.draw_hero(F.heroes["m1"], h_old_pos, st, "m_old", "T_old", cam, rec, fade, 0.0)
            self.draw_hero(F.heroes["m2"], h_new_pos, st, "m_new", "T_new", cam, rec, fade * st["born"], ring_new, st["born"])
        elif which == 2:
            self.draw_hero(F.heroes["m2"], h_old_pos, st, "m_old", "T_old", cam, rec, fade, 0.0)
            self.draw_hero(F.heroes["m3"], h_new_pos, st, "m_new", "T_new", cam, rec, fade * st["born"], ring_new, st["born"])
        else:
            self.draw_hero(F.heroes["m2"], h_new_pos, st, "m_new", "T_new", cam, rec, fade, 0.9 * SMOOTH(tt / 0.4) * (1 - SMOOTH((tt - 2.0) / 0.6)))
        # wall section, lattice, tints, bubbles
        self.draw_wall(st, tt, zc, cam, fade)
        self.draw_washes(st, zc, W, fade, tt)
        if which == 3:
            self.draw_bubbles(st, tt, cam, fade, bub)

    # ------------------------------------------------------------------
    def hero_paths(self, tt, zc0, v0):
        return FL.hero_paths(self.lay, self.which, tt, zc0, v0)

    def boil_bubble(self, tt, zc0, v0):
        return FL.boil_bubble(self.lay, tt, zc0, v0)

    def hero_bubble_r(self, tt):
        return FL.hero_bubble_r(tt)

    def draw_hero(self, hero, pos, st, ch, tkey, cam, rec, vis, ring, halo_vis=None):
        R = self.lay["R"]
        a, ph, pt = st[ch]
        if vis <= 0.004:
            hero.hide()
            return
        pos = np.asarray(pos, float) + FL.jiggle(self.F.hero_jph[hero_name(hero, self.F)], ph, float(FL.agit_amp(a)) * 2.0 * R)[0]
        fh = np.linalg.norm(cam - np.array(rec["tgt"])) * 36.0 / rec["lens"]
        hero.update(pos, R * min(1.0, vis * 1.5), st[tkey], cam, t=pt, ring=ring, halo=vis if halo_vis is None else halo_vis, halo_scale=3.0,
                    ring_lift=1.0, ring_scale=4.0, ring_w=max(0.12 * R, 0.0008 * fh))

    # ------------------------------------------------------------------
    def draw_wall(self, st, tt, zc, cam, fade):
        lay = self.lay
        r_o, r_i = lay["r_o"], lay["r_i"]
        tw = r_o - r_i
        which = self.which
        hot_inner = which != 2
        if which != 2:
            colf = lambda T: np.array(C.temp_color_lin(T), np.float32)
            T_hot, T_cold = 318.0, 285.0
        else:
            T_hot, T_cold = 41.0, 30.0
            colf = lambda T: FX.stretched_temp_color(T, 27.0, 43.0)
        c_hot, c_cold = colf(T_hot), colf(T_cold)
        M = 10
        u = np.linspace(0.0, 1.0, M + 1)
        front_c = (st["front_ph"] * 1.5 - 0.25)
        wave = np.exp(-((u - front_c) / 0.16) ** 2) * st["front"]
        V, Fc, Cc = [], [], []
        off = 0
        zA, zB = zc - 0.10, zc + 0.10
        for s in (-1.0, 1.0):
            ws = s * (r_i + u * tw) if hot_inner else s * (r_o - u * tw)
            for z in (zA, zB):
                for w in ws:
                    V.append(FL.lay_P(lay, w, -0.00004, z))
            col = (c_hot[None, :] * (1 - u[:, None]) + c_cold[None, :] * u[:, None]) * (0.55 + 1.3 * wave[:, None]) * fade
            col4 = np.c_[col, np.ones(M + 1)]
            Cc += [col4, col4]
            for j in range(M):
                a0, a1 = off + j, off + j + 1
                b0, b1 = off + M + 1 + j, off + M + 1 + j + 1
                Fc += [[a0, a1, b1], [a0, b1, b0]]
            off += 2 * (M + 1)
        self.wall.hide_render = False
        FX.set_mesh(self.wall, np.array(V), np.array(Fc, np.int32), {"col": (np.concatenate(Cc), "FLOAT_COLOR")}, smooth=False)
        # lattice of metal atoms: 4 rows across the wall, vibrating more on the hot side, boosted by the front
        rows = 4
        dz = 0.00068
        rho = 0.00025
        z_lo, z_hi = zc - 0.052, zc + 0.052
        j0 = int(math.ceil((z_lo - lay["base"][2] * 0.0) / dz)) if False else None
        zs = np.arange(math.floor(z_lo / dz), math.ceil(z_hi / dz)) * dz
        a_w, ph_w, _pt = st["wall"]
        pts, cols = [], []
        rng = np.random.default_rng(5)
        for s in (-1.0, 1.0):
            for k in range(rows):
                hot_k = 1.0 - 0.75 * k / (rows - 1)
                uk = (k + 0.5) / rows
                wk = s * (r_i + uk * tw) if hot_inner else s * (r_o - uk * tw)
                stag = 0.5 * dz if (k % 2) else 0.0
                jph = np.random.default_rng(100 + k + int(s + 1)).uniform(0, 2 * math.pi, (len(zs), 3, 3))
                boost = 1.0 + 1.5 * st["front"] * float(np.exp(-((uk - front_c) / 0.2) ** 2))
                amp = (0.06 + 0.28 * a_w * hot_k) * dz * boost
                jg = FL.jiggle(jph + 0.0, ph_w * 0.6, amp)
                for i, z in enumerate(zs):
                    pts.append(FL.lay_P(lay, wk + jg[i, 0], jg[i, 1] - 0.00012, z + stag + jg[i, 2]))
                    mix = hot_k * 0.45
                    base_c = np.array([0.62, 0.66, 0.72]) * (1 - mix) + (c_hot if hot_inner or True else c_cold) * mix * np.array([1.0, 0.9, 0.8])
                    cols.append(base_c * (0.8 + 0.5 * boost * 0.5))
        pts = np.array(pts)
        cols = np.array(cols, np.float32)
        sv, sf = FX.unit_sphere(1)
        n = len(pts)
        Vv = (sv[None] * rho + pts[:, None, :]).reshape(-1, 3)
        Ff = (sf[None] + (np.arange(n) * len(sv))[:, None, None]).reshape(-1, 3)
        Cc = np.repeat(np.c_[cols * fade, np.ones(n)][:, None, :], len(sv), axis=1).reshape(-1, 4)
        self.lat.hide_render = False
        FX.set_mesh(self.lat, Vv, Ff, {"col": (Cc, "FLOAT_COLOR")})

    # ------------------------------------------------------------------
    def draw_washes(self, st, zc, W, fade, tt):
        """Region tints (8 to 12 % of the circuit colour) behind the molecules."""
        lay = self.lay
        r_i, r_o, pitch = lay["r_i"], lay["r_o"], lay["pitch"]
        which = self.which
        z0, z1 = zc - 0.10, zc + 0.10
        if which != 3:
            inner = "primary" if which == 1 else "cooling"
            outer = "secondary" if which == 1 else "steam"
            segs = 24
            th = np.linspace(0.0, math.pi, segs + 1)
            V, Fc = [], []
            for z in (z0, z1):
                for q in th:
                    V.append(FL.lay_P(lay, 0.985 * r_i * math.cos(q), 0.985 * r_i * math.sin(q), z))
            for j in range(segs):
                Fc += [[j, j + 1, segs + 1 + j + 1], [j, segs + 1 + j + 1, segs + 1 + j]]
            col = FX.lin(WASH_COLORS[inner])
            self.wash["in"].fill(np.array(V), np.array(Fc, np.int32), np.tile(np.r_[col, 1.0], (len(V), 1)), np.full(len(V), 0.10 * fade))
        else:
            self.wash["in"].hide()
            outer = "secondary"
        wl, wh = (-0.95 * pitch, 1.9 * pitch) if which != 2 else (-1.9 * pitch, 0.95 * pitch)
        V = [FL.lay_P(lay, w, 0.040, z) for z in (z0, z1) for w in (wl, wh)]
        col = FX.lin(WASH_COLORS[outer])
        self.wash["out"].fill(np.array(V), np.array([[0, 1, 3], [0, 3, 2]], np.int32), np.tile(np.r_[col, 1.0], (4, 1)), np.full(4, 0.10 * fade))
        if which == 2:        # the liquid film on the tube: a thin band along the outer wall, growing while the steam molecule lands
            gth = 0.0012 + 0.0016 * SMOOTH((tt - 1.6) / 2.0)
            s = lay["side"]
            ang = np.linspace(0.0, math.pi, 24)
            V, Fc, A = [], [], []
            for z in (z0, z1):
                for q in ang:
                    for rr, al in ((r_o + 0.0002, 0.0), (r_o + 0.0004 + 0.5 * gth, 1.0), (r_o + 0.0004 + gth, 0.0)):
                        V.append(FL.lay_P(lay, s * rr * math.cos(q) * 1.0, rr * math.sin(q), z))
                        A.append(al)
            nA = len(ang) * 3
            for j in range(len(ang) - 1):
                for m in range(2):
                    a0, a1 = j * 3 + m, (j + 1) * 3 + m
                    b0, b1 = nA + j * 3 + m, nA + (j + 1) * 3 + m
                    Fc += [[a0, a1, b1], [a0, b1, b0]]
            colf = FX.lin("#BFE3F2")
            Av = np.array(A) * 0.20 * fade * SMOOTH((tt - 1.4) / 1.6)
            self.wash["film"].fill(np.array(V), np.array(Fc, np.int32), np.tile(np.r_[colf, 1.0], (len(V), 1)), Av)
        else:
            self.wash["film"].hide()

    # ------------------------------------------------------------------
    def bubbles(self, tt, zc0, v0):
        """All bubbles at scene time tt: list of (centre w, centre z, radius, visibility); the last one is the hero's."""
        lay = self.lay
        out = []
        for s in self.sites:
            u = ((tt - s["t0"]) / s["per"]) % 1.0
            grow = 0.62
            r = s["rmax"] * math.sqrt(min(u / grow, 1.0))
            z = zc0 + s["z"] + (0.0 if u < grow else 1.15 * v0 * (u - grow) * s["per"])
            w = s["k"] * lay["pitch"] + s["side"] * (lay["r_o"] + 0.85 * r)
            vis = float(SMOOTH(u / 0.08) * (1.0 - SMOOTH((u - 0.96) / 0.04)))
            if r > 0.0002 and vis > 0.02:
                out.append((w, z, r, vis))
        wb, zb, rb = self.boil_bubble(tt, zc0, v0)
        if rb > 0.0002:
            out.append((wb, zb, rb, 1.0))
        return out

    def draw_bubbles(self, st, tt, cam, fade, bub):
        lay = self.lay
        wpx = FX.wpp(lay["base"], cam, self.lens)
        parts, mpos, msz = [], [], []
        for i, (w, z, r, vis) in enumerate(bub):
            c = FL.lay_P(lay, w, max(0.9 * r, 2.6 * lay["R"]), z)
            last = i == len(bub) - 1 and r > 0.0
            parts.append(FX.ring_mesh(c, cam, r, max(r * (0.05 if last else 0.12), 1.4 * wpx), FX.lin("#F7F3EA"), alpha=0.85 * vis * fade, segs=48))
            if i < len(self.sites) * 1 and not last:
                for k in range(3):
                    mpos.append(c + lay["w"] * self.bm_off[i % len(self.bm_off), k, 0] * r * 0.55 + lay["ax"] * self.bm_off[i % len(self.bm_off), k, 1] * r * 0.55)
                    msz.append(vis)
        if parts:
            self.bub.fill(*FX.merge(parts))
        else:
            self.bub.hide()
        if mpos:
            n = len(mpos)
            par = self.bm_par
            a = st["out_near"][0]
            jg = FL.jiggle(par.jph[:n], st["out_near"][1], float(FL.agit_amp(a)) * 2.0 * lay["R"])
            R = FX.rodrigues(par.axes[:n], par.ang0[:n] + par.spin[:n] * 0.9 * st["out_near"][2])
            V, Fm, Cc = FX.molecule_mesh(np.array(mpos) + jg, lay["Rc"] * par.size[:n] * np.array(msz) * fade, R, 0.24, subdiv=2, sides=8)
            self.bubmol.hide_render = False
            FX.set_mesh(self.bubmol, V, Fm, {"col": (Cc, "FLOAT_COLOR")})
        else:
            self.bubmol.hide_render = True


def hero_name(hero, F):
    for k, v in F.heroes.items():
        if v is hero:
            return k
    return "m1"


class ShaftCue:
    """Rotation cue of the turbine shaft (spec section 6, revised): three thin emissive stripes painted on the bare shaft (the journals between the casings,
    outside the casing), turning with the rotor angle of the plan, and one thin curved arrow (120 degree arc, warm white) around the shaft that shows the
    direction. Nothing floats: the stripes sit 1.5 cm above the shaft surface, the arrow hugs it. Widths have a floor of a few pixels so that they read."""

    STRIPE_COL, ARROW_COL = "#FFC25A", "#FFF1D6"

    def __init__(self, col):
        self.layer = FX.Layer("v3_shaft_cue", strength=5.0, col=col)

    @staticmethod
    def _strip(V, F, C, A, x0, x1, r, phis, col, alphas, y, z):
        """Quad strip on the cylinder surface between x0 and x1 along the angles phis."""
        off = len(V)
        for ph, al in zip(phis, alphas):
            for xx in (x0, x1):
                V.append((xx, y + r * math.cos(ph), z + r * math.sin(ph)))
                C.append(np.r_[col, 1.0])
                A.append(al)
        for j in range(len(phis) - 1):
            a, b, c, d = off + 2 * j, off + 2 * j + 1, off + 2 * j + 2, off + 2 * j + 3
            F += [[a, b, d], [a, d, c]]

    def draw(self, angle, spans, arrow, cam, alpha, lens, y=0.0, z=12.5, n=3):
        """spans: [(x0, x1, shaft radius)] of the bare shaft; arrow: dict(x, r, w, arc_deg) or None; cam: camera position (the arrow faces it)."""
        if alpha <= 0.004:
            self.layer.hide()
            return
        V, F, C, A = [], [], [], []
        col_s, col_a = FX.lin(self.STRIPE_COL), FX.lin(self.ARROW_COL)
        cam = np.asarray(cam, float)
        for (x0, x1, r) in spans:
            mid = np.array([0.5 * (x0 + x1), y, z])
            px = FX.wpp(mid, cam, lens)                                      # metres per pixel of the 2700 px frame
            half = max(0.125 * r, 4.5 * px) / r                              # half width of a stripe (rad): a quarter of the shaft radius, never under 9 px
            for k in range(n):
                c = angle + 2.0 * math.pi * k / n
                self._strip(V, F, C, A, x0, x1, r + 0.015, c + half * np.linspace(-1.0, 1.0, 4), col_s, [0.95 * alpha] * 4, y, z)
        if arrow:
            xa, ra, w, arc = arrow["x"], arrow["r"], arrow["w"], math.radians(arrow["arc_deg"])
            px = FX.wpp(np.array([xa, y, z]), cam, lens)
            w = max(w, 7.0 * px)
            phi_c = math.atan2(cam[2] - z, cam[1] - y)
            m = 28
            phis = phi_c + arc * (np.linspace(0.0, 1.0, m) - 0.5)
            al = alpha * (0.25 + 0.75 * np.linspace(0.0, 1.0, m))             # the tail fades: the arrow runs toward increasing angle (the rotation)
            self._strip(V, F, C, A, xa - 0.5 * w, xa + 0.5 * w, ra, phis, col_a, al, y, z)
            ph_end = phis[-1]
            head = 0.34 * arc / 1.0 * 0.5
            off = len(V)
            for xx, ph in ((xa - 2.4 * w, ph_end), (xa + 2.4 * w, ph_end), (xa, ph_end + head)):
                V.append((xx, y + ra * math.cos(ph), z + ra * math.sin(ph)))
                C.append(np.r_[col_a, 1.0])
                A.append(alpha)
            F.append([off, off + 1, off + 2])
        self.layer.fill(np.array(V, float), np.array(F, np.int32), np.array(C, float), np.array(A, float))


class CondenserScene:
    """Condenser cut-away (spec section 5): the cold cooling water inside every tube of the first shell (teal discs on the cut tube ends, instanced tubes
    stay the real geometry), and the liquid water crowd collecting in the hotwell. The steam crowd coming down from the LP exhaust is the track crowd."""

    def __init__(self, F):
        self.F = F
        c = FL.COND
        col = F.col
        x, z = FL.condenser_lattice(FL.COND_SYM_OD)
        self.build_tubes(x, z)
        rng = np.random.default_rng(7)
        # hotwell crowd (liquid water): blue noise in the water box
        hw = c["width"] / 2
        self.Rc = 0.25 * FL.CROWD_SCALE
        z_lo, z_hi = c["hotwell_z"] + 0.15, c["hotwell_z"] + 0.1 + c["hotwell_h"]
        lo = np.array([c["xc"] - hw + 0.6, c["ycut"] + 0.5, z_lo + 0.25])
        hi = np.array([c["xc"] + hw - 0.6, c["ycut"] + 6.0, z_hi - 0.25])
        pts = []
        for _ in range(4000):
            q = lo + (hi - lo) * rng.random(3)
            if all(np.sum((q - p) ** 2) > (3.0 * self.Rc) ** 2 for p in pts):
                pts.append(q)
            if len(pts) >= 260:
                break
        self.P0 = np.array(pts)
        self.hw_rank = rng.random(len(pts))
        self.par = FL.Particles(len(pts), 17)
        self.hw_ob = FX.new_object("crowd_hotwell", FX.fx_collection(), FX.molecule_material("h2o_crowd_hotwell", emit=0.55, rough=0.55))

    def build_tubes(self, x, z, m=14, length=0.5, depth=0.12):
        """Symbolic tube ends of the first shell (the real 25 mm tubes are sub-pixel here): short steel tubes seen end-on, cut at the cut plane, a dark rim,
        a bore and the cold water inside (teal disc at the bottom of the bore, brighter in the middle). Static geometry, built once."""
        c = FL.COND
        F = self.F
        r_o = FL.COND_SYM_OD / 2
        r_i = r_o - 0.006
        y0 = c["ycut"]
        ang = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
        cs, sn = np.cos(ang), np.sin(ang)
        n = len(x)

        def ring(r, y):
            return np.stack([x[:, None] + r * cs[None, :], np.full((n, m), y), z[:, None] + r * sn[None, :]], axis=2)       # (n, m, 3)

        Vs = np.concatenate([ring(r_o, y0), ring(r_o, y0 + length), ring(r_i, y0), ring(r_i, y0 + depth)], axis=1).reshape(-1, 3)      # 4m vertices per tube
        base = (np.arange(n) * 4 * m)[:, None]
        j = np.arange(m)
        jn = (j + 1) % m
        quads = []
        for ra, rb in ((0, 1), (0, 2), (2, 3)):                        # outer wall, rim, bore
            a_, b_ = ra * m, rb * m
            quads.append(np.stack([a_ + j, a_ + jn, b_ + jn, b_ + j], axis=1))
        q = np.concatenate(quads)
        Fq = (base[:, :, None] + q[None, :, :]).reshape(-1, 4)
        Fs = np.concatenate([Fq[:, [0, 1, 2]], Fq[:, [0, 2, 3]]])
        steel = FX.new_object("v3_cond_tubes", F.col, F.flat_material("v3_cond_tube_steel", (0.018, 0.02, 0.024), 0.0, 0.7))
        FX.set_mesh(steel, Vs, Fs.astype(np.int32), {}, smooth=True)
        link_recv(F.A, steel)
        # water disc: centre and ring (m + 1 vertices per tube)
        cen = np.stack([x, np.full(n, y0 + depth), z], axis=1)
        Vw = np.concatenate([cen[:, None, :], ring(r_i * 0.98, y0 + depth)], axis=1).reshape(-1, 3)
        basew = (np.arange(n) * (m + 1))[:, None]
        tri = np.stack([np.zeros(m, int), 1 + j, 1 + jn], axis=1)
        Fw = (basew[:, :, None] + tri[None, :, :]).reshape(-1, 3)
        rng = np.random.default_rng(7)
        shade = 0.8 + 0.2 * rng.random(n)
        teal = FX.lin("#19C3C3")
        edge = np.r_[1.0, np.full(m, 0.6)]                              # bright centre, darker edge: a round, wet look
        cols = teal[None, None, :] * shade[:, None, None] * edge[None, :, None]
        self.water = FX.new_object("v3_cond_water", F.col, FX.emission_attr_material("v3_cond_water", 1.0))
        FX.set_mesh(self.water, Vw, Fw.astype(np.int32), {"col": (np.concatenate([cols.reshape(-1, 3), np.ones((n * (m + 1), 1))], axis=1), "FLOAT_COLOR")}, smooth=True)
        link_recv(F.A, self.water)
        self.steel = steel

    def frame(self, rec, fx, cam, fade=1.0):
        self.water.hide_render = False
        self.steel.hide_render = False
        par = self.par
        n = len(self.P0)
        a = 0.35
        ph = 2.0 * math.pi * FL.agit_freq(a) * rec["t"]
        P = self.P0 + FL.jiggle(par.jph[:n], ph, float(FL.agit_amp(a)) * 2.0 * 0.25)
        R = FX.rodrigues(par.axes[:n], par.ang0[:n] + par.spin[:n] * 0.9 * rec["t"] * FL.agit_tumble(a))
        # the hotwell fills while the steam condenses: molecules appear one after the other from 4.8 s of the shot, when the camera comes down to it
        g = np.clip((float(fx.get("tt", 99.0)) - 4.8) / 1.8 * 1.6 - self.hw_rank * 0.6, 0.0, 1.0)
        V, Fm, Cc = FX.molecule_mesh(P, self.Rc * par.size[:n] * fade * g, R, 0.5, subdiv=2, sides=8)
        self.hw_ob.hide_render = False
        FX.set_mesh(self.hw_ob, V, Fm, {"col": (Cc, "FLOAT_COLOR")})


def _cond_lanes():
    """Lanes (x, y) of the steam above the tube bundle with chains of molecules along z (blue noise, shared speed per lane)."""
    c = FL.COND
    hw = c["width"] / 2
    Rc = 0.25 * FL.CROWD_SCALE
    rng = np.random.default_rng(29)
    lo = np.array([c["xc"] - hw + 0.8, c["ycut"] + 0.7])
    hi = np.array([c["xc"] + hw - 0.8, c["ycut"] + 6.5])
    pts = np.zeros((0, 2))
    for _ in range(30):
        q = lo + (hi - lo) * rng.random((400, 2))
        for p in q:
            if len(pts) < 70 and (len(pts) == 0 or np.min(np.sum((pts - p) ** 2, axis=1)) > (1.5) ** 2):
                pts = np.vstack([pts, p])
    z_top, z_bot = c["flange_z"] - 0.9, c["bundle_top"] + 0.3
    q, z0, e0 = chains(rng, pts, 3.2, z_bot, z_top)
    return q, z0, e0, z_top, z_bot


def steam_frame(self, rec, fx, cam, hero_pos, hz_ref, ag, vis):
    """Steam coming down from the LP exhaust over the tube bundle: a sparse crowd on the hero's flow (same velocity law, spread +-10 %), fading out
    on the tubes where it condenses (R1, R2)."""
    if not hasattr(self, "lanes"):
        self.lanes = _cond_lanes()
        q, z0, e0, z_top, z_bot = self.lanes
        self.sp = FL.Particles(len(q), 41)
        self.sp.eps = e0
        self.st_ob = FX.new_object("crowd_cond_steam", FX.fx_collection(), FX.molecule_material("h2o_crowd_cond_steam", emit=0.55, rough=0.55))
    q, z0, e0, z_top, z_bot = self.lanes
    par = self.sp
    n = len(q)
    H = z_top - z_bot
    dz = (hero_pos[2] - hz_ref) * (1.0 + e0)                   # the hero goes down (negative), so does the crowd
    z = z_top - ((z_top - z0) - dz) % H
    a_h, ph, pt = ag
    Rc = 0.25 * FL.CROWD_SCALE
    P = np.stack([q[:, 0], q[:, 1], z], axis=1) + FL.jiggle(par.jph[:n], ph, float(FL.agit_amp(a_h)) * 2.0 * 0.25)
    fade_z = FL.smoothstep((z - z_bot) / 1.2) * FL.smoothstep((z_top - z) / 0.8)
    keep = (fade_z > 0.05) & FL.clear_line(P, cam, hero_pos, 0.25 * 4.6)
    ii = np.nonzero(keep)[0]
    if len(ii) == 0:
        self.st_ob.hide_render = True
        return
    self.st_ob.hide_render = False
    R = FX.rodrigues(par.axes[ii], par.ang0[ii] + par.spin[ii] * 0.9 * pt)
    V, Fm, Cc = FX.molecule_mesh(P[ii], Rc * par.size[ii] * fade_z[ii] * vis, R, 0.5, subdiv=2, sides=8)
    FX.set_mesh(self.st_ob, V, Fm, {"col": (Cc, "FLOAT_COLOR")})
    self.last_steam = dict(P=P[ii], idx=ii, jg=FL.jiggle(par.jph[:n], ph, float(FL.agit_amp(a_h)) * 2.0 * 0.25)[ii])


CondenserScene.steam = steam_frame


def box_mesh(x0, x1, y0, y1, z0, z1):
    """Closed axis aligned box as (V, F)."""
    V = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)
    return V, F


class FillScene:
    """Water film on one fill sheet, seen from the side in cut (spec section 7, revised). The camera looks along +y; its near clip plane cuts the scene
    FL.FILL_CUT in front of the hero plane. The sheet is a flat slab (flutes not resolved), the film is a thin dense layer of water molecules (all the
    same world size) sliding down on its front face at the film speed, the hero sits on the film surface and jiggles hardest, then leaves the surface
    into the gap in the next shot. The air that rises in the gap is drawn as three soft upward arrows (no air molecules). Every position is a pure
    function of the hero's simulated time and of the video time."""

    Z_LO, Z_HI = FL.FILL_Z_LO, FL.FILL_Z_HI
    V_FILM = 0.075                # m per simulated second (from the 1D model: the hero descends 0.675 m in 9.1 s)
    V_AIR = FL.FILL_AIR_V         # m/s on screen: speed of the air arrows (the hero's own speed in the air, 0.25 frame heights per second)
    SHEET_T = 0.03

    def __init__(self, F):
        self.F = F
        lay = FL.fill_layout(F.TR)
        self.lay = lay
        self.SIM_ENTER = lay["sim_enter"]
        self.y_c, self.x_sheet = lay["y_c"], lay["x_sheet"]
        self.y_cut = self.y_c - FL.FILL_CUT
        R = FL.ZONE_R["m3"]["tower_fill"]
        self.Rc = R * FL.CROWD_SCALE
        rng = np.random.default_rng(53)
        # film molecules: lanes along y (depth behind the cut plane), chains along z; a lane shares its speed offset
        ext = FL.H2O_EXT * self.Rc
        self.y_lo = self.y_cut + 3.0 * ext
        lanes = self.y_lo + np.arange(5) * 2.35 * ext
        self.y_hi = float(lanes[-1]) + ext
        q = np.stack([lanes, np.zeros(len(lanes))], axis=1)
        qq, z0, e0 = chains(rng, q, 2.4 * ext, self.Z_LO, self.Z_HI)
        self.f_y, self.f_z0, self.f_e = qq[:, 0], z0, e0
        self.f_par = FL.Particles(len(z0), 61)
        col = F.col
        self.f_ob = FX.new_object("crowd_fill_film", col, FX.molecule_material("h2o_crowd_fill", emit=0.55, rough=0.5))
        # the sheet and the next one (darker: it only shows the gap), flat slabs cut by the near clip plane
        y0, y1 = self.y_cut - 0.1, self.y_c + 0.5
        mat1 = F.flat_material("v3_fill_sheet", (0.022, 0.026, 0.032), 0.0, 0.75)
        mat2 = F.flat_material("v3_fill_sheet_next", (0.010, 0.012, 0.015), 0.0, 0.85)
        self.sheets = []
        for nm, x0, mat in (("v3_fill_sheet", lay["x_sheet"] - self.SHEET_T, mat1), ("v3_fill_sheet_next", lay["x_next"], mat2)):
            V, Fa = box_mesh(x0, x0 + self.SHEET_T, y0, y1, self.Z_LO - 0.8, self.Z_HI + 0.8)
            ob = FX.new_object(nm, col, mat)
            FX.set_mesh(ob, V, Fa, {}, smooth=False)
            link_recv(F.A, ob)
            self.sheets.append(ob)
        self.air = FX.Layer("v3_fill_air", strength=2.6, col=col)
        self.last = None

    def x_surface(self, y):
        return self.x_sheet + FL.FILL_STANDOFF + 0.0 * np.asarray(y, float)

    def x_front(self, y, R):
        """x of the film molecules (and of the hero on the film): the sheet is flat, so it does not depend on y."""
        return self.x_surface(y) + 1.1 * R

    def hero_shift(self, fx, p0, R):
        """Move of the hero from its track position to the film layer, then into the gap when it leaves the film (fill2)."""
        return np.array([self.x_front(p0[1], R) + FL.fill_detach(fx["shot"], fx["tt"]) - p0[0], 0.0, 0.0])

    def arrows(self, tt, alpha=1.0):
        """Three soft arrows rising in the gap: (x, z) of each arrow follows the video time; they fade in and out at the ends of the window."""
        lay = self.lay
        xg = lay["x_gap"]
        H = 2.4
        V, Fa, Cc, A = [], [], [], []
        col = FX.lin("#A9D2FF")
        for k in range(3):
            zc = (self.Z_LO - 0.2) + ((k * H / 3.0 + self.V_AIR * tt) % H)
            fade = float(FL.smoothstep((zc - (self.Z_LO - 0.2)) / 0.3) * FL.smoothstep(((self.Z_LO - 0.2) + H - zc) / 0.3))
            L, w, hw, hl = 0.40, 0.016, 0.052, 0.085
            y = self.y_c + 0.02
            off = len(V)
            # shaft: tail (bottom, transparent) to the base of the head, then the head triangle
            pts = [(xg - 0.5 * w, zc - L), (xg + 0.5 * w, zc - L), (xg - 0.5 * w, zc - hl), (xg + 0.5 * w, zc - hl),
                   (xg - hw, zc - hl), (xg + hw, zc - hl), (xg, zc)]
            als = [0.0, 0.0, 0.62, 0.62, 0.7, 0.7, 0.7]
            for (xx, zz), al in zip(pts, als):
                V.append((xx, y, zz))
                Cc.append(np.r_[col, 1.0])
                A.append(al * fade * alpha)
            Fa += [[off, off + 1, off + 3], [off, off + 3, off + 2], [off + 4, off + 5, off + 6]]
        self.air.fill(np.array(V, float), np.array(Fa, np.int32), np.array(Cc, float), np.array(A, float))

    def frame(self, rec, fx, cam, hero_pos, sim, ag, R_h, vis):
        """hero_pos: hero centre (m), already in the film layer (or in the gap)."""
        for ob in self.sheets:
            ob.hide_render = False
        a_h, ph, pt = ag
        a_c = 0.55 * a_h                                                  # the film is less agitated than the hero at its surface
        ph_c = 2.0 * math.pi * float(FL.agit_freq(a_c)) * FL.FILL_CALM_FREQ * rec["t"]
        tt = rec["t"]
        Rc = R_h * FL.CROWD_SCALE
        par = self.f_par
        n = len(self.f_z0)
        H = self.Z_HI - self.Z_LO
        disp = self.V_FILM * (sim - self.SIM_ENTER) * (1.0 + self.f_e)
        z = self.Z_HI - ((self.Z_HI - self.f_z0) + disp) % H
        P = np.stack([self.x_front(self.f_y, Rc / FL.CROWD_SCALE), self.f_y, z], axis=1)
        jg = FL.jiggle(par.jph[:n], ph_c, float(FL.agit_amp(a_c)) * 2.0 * Rc)
        P = P + jg
        keep = FL.clear_line(P, cam, hero_pos, R_h * 4.6) & (np.linalg.norm(P - hero_pos, axis=1) > R_h * 3.2)
        ii = np.nonzero(keep)[0]
        if len(ii):
            R = FX.rodrigues(par.axes[ii], par.ang0[ii] + par.spin[ii] * 0.9 * pt * 0.6)
            V, Fm, Cc = FX.molecule_mesh(P[ii], Rc * par.size[ii] * vis, R, 0.68, subdiv=2, sides=8)
            self.f_ob.hide_render = False
            FX.set_mesh(self.f_ob, V, Fm, {"col": (Cc, "FLOAT_COLOR")})
        else:
            self.f_ob.hide_render = True
        self.last_film = dict(P=P[ii], idx=ii, jg=jg[ii])
        self.arrows(tt, 1.0)
