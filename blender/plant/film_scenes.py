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
import film_liquid as LQ
import fx as FX

SMOOTH = FX.smoothstep
LQ_W = FL.LIQ_W
WASH_COLORS = {"primary": "#F08A4B", "secondary": "#E9C46A", "cooling": "#5BC0C8", "steam": "#DCE6EE"}


def link_recv(A, ob):
    for rc in (A.ST["recv_all"], A.ST["recv"]["nuclear"]):
        if ob.name not in rc.objects:
            rc.objects.link(ob)


wrap = FL.wrap_sym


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
        P, dz, a_i, jg = FL.plane_crowd_world(self.par, self.wn, self.z0, self.dwall, lay, tt, v0, zc, zc0, cf, W, a_far, a_near, ph, R_h, d0)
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


dart, chains = FL.dart, FL.chains          # pure numpy layout helpers live in flow.py (the plan needs them without Blender)


SG_SIGMA = 2.5                        # absorption of the secondary water of the SG cut (1/m): the pocket of the tubes (15 cm) stays clear, the far wall of the shell is hidden
SG_MILK = 1.8                   # scatter density (1/m) of the milky water at the top of the bundle (void fraction 0.74)
SG_EMIT_RATIO = 0.75 / 90.0             # same far field colour as the other liquid looks (emission over absorption)
BOIL_BLUE = (0.0010, 0.0180, 0.0385)     # linear colour of the liquid of the boiling close-up (the dark navy of the approved core look)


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
        crowd = FL.flow_crowd(3 if which == 4 else which, lay)
        if crowd["inside"] is not None:
            q, z0, e0 = crowd["inside"]
            self.inside = PlaneCrowd(f"in{which}", q, z0, r_i - np.hypot(q[:, 0], q[:, 1]), 2, lum=0.5, eps=e0)
        else:
            self.inside = None
        q, z0 = crowd["outside"]
        self.cent = crowd["cent"]
        self.outside = PlaneCrowd(f"out{which}", q, z0, np.maximum(np.hypot(q[:, 0], q[:, 1]) - r_o, 0.0), 4, lum=0.5)
        if crowd["film"] is not None:        # which == 2: liquid film on the outer wall of the central tube, a dense thin layer of cold molecules
            q, z0 = crowd["film"]
            self.film = PlaneCrowd("film2", q, z0, np.zeros(len(q)), 6, lum=0.5, tint=np.array([0.7, 0.88, 1.0], np.float32))
        else:
            self.film = None
        if which in (3, 4):                  # boiling bubbles: sites on the tube surfaces, growth then detachment and rise at 1.15 x the flow speed
            self.sites, self.bm_off = (FL.chain_sites(crowd["sites"]) if which == 4 else crowd["sites"]), crowd["bm_off"]
            self.bm_par = FL.Particles(len(self.sites) * 4 + 4, 12)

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
        if fx.get("liquid") and self.which in (3, 4):
            return self.frame_liquid(rec, fx, cam)
        liq2 = bool(fx.get("liquid")) and self.which == 2          # film v4 (fix round): relay 2 with the liquid as a medium inside the tube
        if liq2:
            self.liq2_setup()
        else:
            self.liq_hide()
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
        if liq2:                                                     # cooling water inside the tube: packed liquid crowd (molecules almost touching), one flow
            self.inside.ob.hide_render = True
            P, dz, a_i = self.liq_in.world(lay, tt, v0, zc, zc0, cf, LQ_W, st["in_far"][0], st["in_near"][0], st["in_far"][1], R)
            keep = FL.clear_line(P, cam, h_new_pos, R * 4.6) & (np.abs(dz) < LQ_W * 0.98)
            self.liq_in.draw(P, keep, Rc, st["in_far"][2], fade)
            self.snap["sets"].append(dict(name="inside", P=P, jg=self.liq_in.last_jg, keep=keep, hero="new"))
        elif self.inside is not None:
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
        self.draw_washes(st, zc, W, fade, tt, liquid=liq2)
        if which == 3:
            self.draw_bubbles(st, tt, cam, fade, bub)
        if liq2:                                                     # the cut face of the cooling water: a translucent blue strip across the tube bore
            orig = lay["base"] + lay["ax"] * zc
            ri = lay["r_i"]
            Vf = np.array([orig + lay["w"] * a_ + lay["ax"] * b_ + lay["n"] * 0.00012 for a_, b_ in ((-ri, -W), (ri, -W), (ri, W), (-ri, W))])
            self.liq.set_face(Vf, np.array([[0, 1, 2], [0, 2, 3]], np.int32), np.full(4, fade))
            self.bd_map.inputs["Location"].default_value = (0.0, -0.25 * v0 * tt, 0.0)

    # ------------------------------------------------------------------
    # Film v4, spec section 7: the boiling close-up with the liquid as a medium
    # ------------------------------------------------------------------
    def liq_hide(self):
        lq = getattr(self, "liq", None)
        if lq is not None:
            for ob in self.obs:
                ob.data.materials.clear()
                for m_ in self.ghost_mats[ob.name]:
                    ob.data.materials.append(m_)
            lq.hide()
            self.bd.hide_render = True
            for c in (self.liq_in, self.liq_out):
                c.ob.hide_render = True
            LQ.restore_volume_range()

    def liq2_setup(self):
        """Relay 2 (fix round): the same liquid look as the boiling close-up, but only inside the tube (the outside is steam: no medium, sparse molecules)."""
        if getattr(self, "liq", None) is None:
            self.liq_build()
        for ob in self.obs:                               # the cut tube gets the liquid blue; the neighbours stay the dark ghosts of the steam space
            ob.data.materials.clear()
            for m_ in ([self.mat_liq_tube] if ob.name == f"v3_tube_{self.which}_0" else self.ghost_mats[ob.name]):
                ob.data.materials.append(m_)
        self.bd.hide_render = True
        self.liq.bub.hide_render = True
        self.liq_out.ob.hide_render = True

    def liq_build(self):
        A = self.F.A
        self.liq = LQ.Liquid(A, "boil", sigma=90.0, emit=0.75, noise_scale=90.0, noise_amp=0.75, face_alpha=0.06, stretch=(1.0, 1.0, 0.25))
        for ob in (self.liq.face, self.liq.bub):
            link_recv(A, ob)
        crowd = FL.flow_crowd_liquid(self.lay)
        q, z0 = crowd["inside"]
        self.liq_in = PlaneCrowd("lin3", q, z0, self.lay["r_i"] - np.hypot(q[:, 0], q[:, 1]), 2, lum=0.42, eps=np.zeros(len(q)))
        q, z0 = crowd["outside"]
        self.liq_out = PlaneCrowd("lout3", q, z0, np.maximum(np.hypot(q[:, 0], q[:, 1]) - self.lay["r_o"], 0.0), 4, lum=0.42, eps=np.zeros(len(q)))
        self.liq_ids = {}
        # ONE blue for all the liquid: the backdrop of the water and the inside of the cut tube share one material (same colour, same pattern);
        # the other tubes are neutral steel in front of the backdrop, never tinted
        lay = self.lay
        self.mat_liq_tube = LQ.backdrop_material("v4_liquid_backdrop", lay["base"], lay["w"], lay["ax"], BOIL_BLUE, scale=70.0, amp=0.30)
        self.bd_map = self.mat_liq_tube.node_tree.nodes[self.mat_liq_tube["map_node"]]
        self.bd = FX.new_object("liq_backdrop_boil", self.liq.col, self.mat_liq_tube)
        self.bd.visible_shadow = False
        self.bd.visible_glossy = False
        self.mat_steel = bpy.data.materials["v3_steel"]
        g = bpy.data.materials.new("v4_tube_neutral")
        g.use_nodes = True
        b = g.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.055, 0.055, 0.058, 1.0)
        b.inputs["Metallic"].default_value = 0.45
        b.inputs["Roughness"].default_value = 0.45
        self.mat_liq_outer = g
        self.ghost_mats = {ob.name: list(ob.data.materials) for ob in self.obs}

    def t_chain(self, tb):
        """Scene time of a time tb of the boiling functions (the chain starts its boiling at CHAIN_T1)."""
        return tb + FL.CHAIN_T1 if self.which == 4 else tb

    def liq_source_ids(self, i, cyc, zc0, v0, cf):
        """Indices of the three liquid molecules next to the nucleation site i at the birth of its bubble of cycle cyc: they leave the liquid
        and become the steam molecules of that bubble. Deterministic (positions at the birth time, without jiggle)."""
        key = (i, cyc)
        if key not in self.liq_ids:
            lay, s = self.lay, self.sites[i]
            tb = s["t0"] + cyc * s["per"]
            tq = self.t_chain(tb)
            zcq = zc0 + FL.zoff(self.which, tq)
            wn, z0 = self.liq_out.wn, self.liq_out.z0
            zw = zcq + wrap(z0 + v0 * tq - zcq, LQ_W)
            w_s = s["k"] * lay["pitch"] + s["side"] * (lay["r_o"] + 0.0006)
            _, zb0 = FL.chain_boil(tq, v0) if self.which == 4 else (0.0, zc0)
            z_s = zb0 + s["z"]
            d = np.hypot(wn[:, 0] - w_s, wn[:, 1] - 0.0016) ** 2 + (zw - z_s) ** 2
            self.liq_ids[key] = np.argsort(d)[:3]
        return self.liq_ids[key]

    def liq_anchors(self, rec, cam, bub, cen, P_out, keep, fade):
        """R10 anchors: one given steam bubble (the largest free one in the middle of the frame) and one given liquid molecule (right of the tube)."""
        pr = lambda p: LQ.project_px(cam, rec["tgt"], rec["lens"], rec.get("shift", 0.0), p)
        best = None
        for b, c in zip(bub, cen):
            if b[4] < 0 or b[3] < 0.9:
                continue
            x, y, _ = pr(c)
            if 0.14 * 2160 < x < 0.88 * 2160 and 0.22 * 2700 < y < 0.62 * 2700 and (best is None or b[2] > best[0]):
                best = (b[2], x, y, b[4])
        if best:
            LQ.ANCHORS["steam"] = dict(x=best[1], y=best[2], r=best[0], site=best[3])
        cand = [(i, pr(P_out[i])) for i in np.nonzero(keep)[0]]
        cand = [(i, p) for i, p in cand if 0.60 * 2160 < p[0] < 0.88 * 2160 and 0.28 * 2700 < p[1] < 0.60 * 2700]
        if cand:
            i, p = min(cand, key=lambda t: (t[1][0] - 0.76 * 2160) ** 2 + (t[1][1] - 0.46 * 2700) ** 2)
            LQ.ANCHORS["liquid"] = dict(x=p[0], y=p[1], idx=int(i))

    def frame_liquid(self, rec, fx, cam):
        F, lay, which = self.F, self.lay, self.which
        if getattr(self, "liq", None) is None:
            self.liq_build()
        lq = self.liq
        st = fx["st"]
        tt, fade = fx["tt"], st["fade"]
        v0 = st["v0"]
        R, Rc = lay["R"], lay["Rc"]
        self.show(True)
        for ob in self.obs:
            ob.data.materials.clear()
            ob.data.materials.append(self.mat_liq_tube if ob.name == f"v3_tube_{self.which}_0" else self.mat_liq_outer)
        for k in ("in", "out", "film"):
            self.wash[k].hide()
        self.inside.ob.hide_render = True
        self.outside.ob.hide_render = True
        self.bubmol.hide_render = False
        self.lens = rec["lens"]
        zc0 = float(fx.get("zc0", 0.004))
        zc = zc0 + st["zoff"]                                           # centre of the frame (the camera follows the flow at a fraction of its speed)
        cf = st["zoff"] / (v0 * tt) if tt > 1e-6 else st["cf"]          # the same as an effective fraction, for the helpers that take cf
        W = LQ_W
        chain = which == 4
        tb, zb0 = FL.chain_boil(tt, v0) if chain else (tt, zc0)         # time and origin of the boiling functions
        h_old, hero_pos = self.hero_paths(tt, zc0, v0)
        sites = self.sites
        bub = FL.boil_bubbles_v4(lay, sites, tb, zb0, v0, cf, zc=zc, start_gate=chain)
        self.snap = dict(sets=[], h_old=h_old, h_new=hero_pos)
        # packed liquid: inside the tube (primary water) and between the tubes (secondary water), only in the thin slice behind the cut face
        hid = np.zeros(self.liq_out.n, bool)
        for i, s in enumerate(sites):                                  # the liquid molecules that became steam: gone from the liquid for good
            cyc_now = int(math.floor((tb - s["t0"]) / s["per"]))
            for cyc in range(max(cyc_now - 2, 0 if chain else -99), cyc_now + 1):
                if s["t0"] + cyc * s["per"] <= tb:
                    hid[self.liq_source_ids(i, cyc, zc0, v0, cf)] = True
        P_in, dz, _ = self.liq_in.world(lay, tt, v0, zc, zc0, cf, W, st["in_far"][0], st["in_near"][0], st["in_far"][1], R)
        keep = FL.clear_line(P_in, cam, h_old if chain and st["born"] < 0.5 else hero_pos, R * 4.6) & (np.abs(dz) < W * 0.98)
        self.liq_in.draw(P_in, keep, Rc, st["in_far"][2], fade)
        P_out, dz, _ = self.liq_out.world(lay, tt, v0, zc, zc0, cf, W, st["out_far"][0], st["out_near"][0], st["out_far"][1], R)
        keep = (np.abs(dz) < W * 0.98) & FL.clear_line(P_out, cam, hero_pos, R * 4.6) & ~hid
        pw = (P_out - lay["base"]) @ lay["w"]
        pz = (P_out - lay["base"]) @ lay["ax"]
        for b in bub:                                                    # no liquid molecule inside a bubble
            keep &= np.hypot(pw - b[0], pz - b[1]) > b[2] * 1.05 + Rc * FL.H2O_EXT * 0.9
        self.liq_out.draw(P_out, keep, Rc, st["out_far"][2], fade)
        self.snap["sets"].append(dict(name="outside", P=P_out, jg=self.liq_out.last_jg, keep=keep, hero="new"))
        # hero
        if chain:                                                       # relay 1 then boiling: the old hero (primary water) and the new one, born at the outer wall
            self.draw_hero(F.heroes["m1"], h_old, st, "m_old", "T_old", cam, rec, fade, 0.0)
            ring_new = 0.9 * st["born"] * (1 - SMOOTH((tb - 0.45) / 0.35))        # one ring only: it goes when the bubble takes the hero in (its rim is the marker)
            self.draw_hero(F.heroes["m2"], hero_pos, st, "m_new", "T_new", cam, rec, fade * st["born"], ring_new, st["born"], ring_scale=4.4)
        else:
            self.draw_hero(F.heroes["m2"], hero_pos, st, "m_new", "T_new", cam, rec, fade, 0.9 * SMOOTH(tt / 0.4) * (1 - SMOOTH((tt - 0.45) / 0.35)), ring_scale=5.6)
        self.draw_wall(st, tt, zc, cam, fade)
        # the liquid: a backdrop behind the back row of tubes (one blue, same material as the inside of the cut tube) and the translucent cut face
        orig = lay["base"] + lay["ax"] * zc
        n_bd, hw = 0.046, 0.16
        Vb = np.array([orig + lay["w"] * a_ + lay["ax"] * b_ + lay["n"] * n_bd for a_, b_ in ((-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw))])
        FX.set_mesh(self.bd, Vb, np.array([[0, 1, 2], [0, 2, 3]], np.int32), smooth=False)
        self.bd.hide_render = False
        self.bd_map.inputs["Location"].default_value = (0.0, -0.25 * v0 * tt, 0.0)
        Vf = np.array([orig + lay["w"] * a_ + lay["ax"] * b_ + lay["n"] * 0.00012 for a_, b_ in ((-W, -W), (W, -W), (W, W), (-W, W))])
        lq.set_face(Vf, np.array([[0, 1, 2], [0, 2, 3]], np.int32), np.full(4, fade))
        # bubbles: spheres in the liquid, born on the tube wall; the steam molecules inside them come from the liquid
        cen, rad, vis, mpos, msz = [], [], [], [], []
        for b in bub:
            w, z, r, vv, i, cyc, u = b
            c = FL.lay_P(lay, w, r * 1.02 + 0.0002, z)
            cen.append(c)
            rad.append(r)
            vis.append(vv * fade)
            if i >= 0:
                ids = self.liq_source_ids(i, cyc, zc0, v0, cf)
                e = float(SMOOTH(u / 0.22))
                for k, idx in enumerate(ids):
                    tgt = c + lay["w"] * self.bm_off[i % len(self.bm_off), k, 0] * r * 0.55 + lay["ax"] * self.bm_off[i % len(self.bm_off), k, 1] * r * 0.55
                    mpos.append(P_out[idx] * (1 - e) + tgt * e)
                    msz.append(vv)
        lq.set_bubbles(np.array(cen), np.array(rad), np.array(vis), sub=4)
        self.liq_anchors(rec, cam, bub, cen, P_out, keep, fade)
        if mpos:
            n = len(mpos)
            par = self.bm_par
            a = st["out_near"][0]
            jg = FL.jiggle(par.jph[:n], st["out_near"][1], float(FL.agit_amp(a)) * 2.0 * R)
            Rm = FX.rodrigues(par.axes[:n], par.ang0[:n] + par.spin[:n] * 0.9 * st["out_near"][2])
            V, Fm, Cc = FX.molecule_mesh(np.array(mpos) + jg, Rc * par.size[:n] * np.array(msz) * fade, Rm, 0.55, subdiv=2, sides=8)
            FX.set_mesh(self.bubmol, V, Fm, {"col": (Cc, "FLOAT_COLOR")})
        else:
            self.bubmol.hide_render = True
        self.bub.hide()

    # ------------------------------------------------------------------
    def hero_paths(self, tt, zc0, v0):
        return FL.hero_paths(self.lay, self.which, tt, zc0, v0)

    def boil_bubble(self, tt, zc0, v0):
        return FL.boil_bubble(self.lay, tt, zc0, v0)

    def hero_bubble_r(self, tt):
        return FL.hero_bubble_r(tt)

    def draw_hero(self, hero, pos, st, ch, tkey, cam, rec, vis, ring, halo_vis=None, ring_scale=4.0):
        R = self.lay["R"]
        a, ph, pt = st[ch]
        if vis <= 0.004:
            hero.hide()
            return
        pos = np.asarray(pos, float) + FL.jiggle(self.F.hero_jph[hero_name(hero, self.F)], ph, float(FL.agit_amp(a)) * 2.0 * R)[0]
        fh = np.linalg.norm(cam - np.array(rec["tgt"])) * 36.0 / rec["lens"]
        hero.update(pos, R * min(1.0, vis * 1.5), st[tkey], cam, t=pt, ring=ring, halo=vis if halo_vis is None else halo_vis, halo_scale=3.0,
                    ring_lift=1.0, ring_scale=ring_scale, ring_w=max(0.12 * R, 0.0008 * fh))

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
    def draw_washes(self, st, zc, W, fade, tt, liquid=False):
        """Region tints (8 to 12 % of the circuit colour) behind the molecules. liquid (relay 2, fix round): no tint at all (the inside is the liquid medium,
        the steam outside is clear), only the condensate film on the outer wall, in the one liquid blue."""
        lay = self.lay
        r_i, r_o, pitch = lay["r_i"], lay["r_o"], lay["pitch"]
        which = self.which
        z0, z1 = zc - 0.10, zc + 0.10
        if liquid:
            self.wash["in"].hide()
            self.wash["out"].hide()
        if liquid:
            pass
        elif which != 3:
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
        if not liquid:
            V = [FL.lay_P(lay, w, 0.040, z) for z in (z0, z1) for w in (wl, wh)]
            col = FX.lin(WASH_COLORS[outer])
            self.wash["out"].fill(np.array(V), np.array([[0, 1, 3], [0, 3, 2]], np.int32), np.tile(np.r_[col, 1.0], (4, 1)), np.full(4, 0.10 * fade))
        if which == 2:        # the liquid film on the tube: a thin band along the outer wall, growing while the steam molecule lands
            gth = 0.0012 + 0.0016 * SMOOTH((tt - 1.6) / 2.0)
            if liquid:
                gth = 0.0008 + 0.0010 * SMOOTH((tt - 1.0) / 2.0)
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
            if liquid:                      # the condensate: the liquid blue (same as every liquid of the film), more opaque, present from the start of the shot
                colf = np.array(LQ.LIQUID_RGB, float) * 1.5
                Av = np.array(A) * 0.65 * fade * (0.55 + 0.45 * SMOOTH((tt - 1.0) / 2.0))
            self.wash["film"].fill(np.array(V), np.array(Fc, np.int32), np.tile(np.r_[colf, 1.0], (len(V), 1)), Av)
        else:
            self.wash["film"].hide()

    # ------------------------------------------------------------------
    def bubbles(self, tt, zc0, v0):
        """All bubbles at scene time tt: list of (centre w, centre z, radius, visibility); the last one is the hero's."""
        return [b[:4] for b in FL.boil_bubbles(self.lay, self.sites, tt, zc0, v0)]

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


COND_TUBE_LEN = 8.0          # m: depth of the symbolic tubes behind the cut plane (the real ones run the whole 14 m of the shell)
COND_BORE = 0.7              # m: depth of the bore drawn dark before the cooling water disc


class CondenserScene:
    """Condenser cut-away (spec sections 5, 7 and 8d, fix round): the tubes of the first shell are real 3D cylinders (symbolic 15 cm tubes, 8 m deep, cut by the
    same plane as the shell: rings on the cut face, tubes running back in depth, the cooling water in the bore), a thin condensate film on their outer surface, the
    steam molecules of the track crowd landing on the top row, drops falling, and the hotwell as the liquid medium (one blue, with its surface and a packed crowd
    in a thin slice behind the cut face)."""

    def __init__(self, F):
        self.F = F
        c = FL.COND
        x, z = FL.condenser_lattice(FL.COND_SYM_OD)
        self.tx, self.tz = x, z
        self.build_tubes(x, z)
        self.build_film(x, z)
        self.build_hotwell()
        # drops: condensate falling from the bottom of the banks to the hotwell (liquid tinted molecules)
        self.drops = FX.new_object("crowd_cond_drops", FX.fx_collection(), FX.molecule_material("h2o_crowd_cond_drops", emit=0.55, rough=0.55))
        self.film = FX.new_object("crowd_cond_film", FX.fx_collection(), FX.molecule_material("h2o_crowd_cond_film", emit=0.55, rough=0.55))
        nd = 60
        rr = np.random.default_rng(23)
        cols = np.unique(np.round(x, 3))
        self.d_x = rr.choice(cols, nd)
        self.d_y = c["ycut"] + 0.25 + 1.0 * rr.random(nd)
        self.d_ph = rr.random(nd)
        self.d_par = FL.Particles(nd, 61)
        self.f_par = FL.Particles(80, 62)

    # ------------------------------------------------------------------
    def build_tubes(self, x, z, m=14):
        """Symbolic tubes of the first shell (the real 25 mm tubes are sub-pixel here): 15 cm steel cylinders COND_TUBE_LEN deep behind the cut plane, a rim and a
        bore on the cut face, and the cooling water (the one liquid blue) at the bottom of the bore. Static geometry, built once."""
        c = FL.COND
        F = self.F
        length, depth = COND_TUBE_LEN, COND_BORE
        r_o = FL.COND_SYM_OD / 2
        r_i = r_o - 0.02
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
        steel = FX.new_object("v3_cond_tubes", F.col, F.flat_material("v4_cond_tube_steel", (0.075, 0.085, 0.10), 0.6, 0.38))
        FX.set_mesh(steel, Vs, Fs.astype(np.int32), {}, smooth=True)
        link_recv(F.A, steel)
        # cooling water: centre and ring (m + 1 vertices per tube), the one liquid blue
        cen = np.stack([x, np.full(n, y0 + depth), z], axis=1)
        Vw = np.concatenate([cen[:, None, :], ring(r_i * 0.98, y0 + depth)], axis=1).reshape(-1, 3)
        basew = (np.arange(n) * (m + 1))[:, None]
        tri = np.stack([np.zeros(m, int), 1 + j, 1 + jn], axis=1)
        Fw = (basew[:, :, None] + tri[None, :, :]).reshape(-1, 3)
        rng = np.random.default_rng(7)
        shade = 0.8 + 0.2 * rng.random(n)
        blue = np.array(LQ.LIQUID_RGB, float) * 1.6
        edge = np.r_[1.0, np.full(m, 0.6)]                              # bright centre, darker edge: a round, wet look
        cols = blue[None, None, :] * shade[:, None, None] * edge[None, :, None]
        self.water = FX.new_object("v3_cond_water", F.col, FX.emission_attr_material("v3_cond_water", 1.0))
        FX.set_mesh(self.water, Vw, Fw.astype(np.int32), {"col": (np.concatenate([cols.reshape(-1, 3), np.ones((n * (m + 1), 1))], axis=1), "FLOAT_COLOR")}, smooth=True)
        link_recv(F.A, self.water)
        self.steel = steel

    def build_film(self, x, z, m=12):
        """Condensate film: a thin translucent liquid shell around every tube (thicker on the top rows where the steam lands, see film_frame)."""
        c = FL.COND
        F = self.F
        n = len(x)
        r_f = FL.COND_SYM_OD / 2 + 0.022
        y0 = c["ycut"] + 0.004
        ang = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
        cs, sn = np.cos(ang), np.sin(ang)
        ring = lambda y: np.stack([x[:, None] + r_f * cs[None, :], np.full((n, m), y), z[:, None] + r_f * sn[None, :]], axis=2)
        V = np.concatenate([ring(y0), ring(y0 + COND_TUBE_LEN)], axis=1).reshape(-1, 3)
        base = (np.arange(n) * 2 * m)[:, None]
        j = np.arange(m)
        jn = (j + 1) % m
        q = np.stack([j, jn, m + jn, m + j], axis=1)
        Fq = (base[:, :, None] + q[None, :, :]).reshape(-1, 4)
        self.film_V = V
        self.film_F = np.concatenate([Fq[:, [0, 1, 2]], Fq[:, [0, 2, 3]]]).astype(np.int32)
        top = (z > z.max() - 0.35).astype(float)                           # the first rows: the steam lands here
        up = 0.5 + 0.5 * np.maximum(sn, 0.0)                                # more film on the upper half of a tube
        self.film_A0 = (np.tile(np.concatenate([up, up]), (n, 1)) * (0.45 + 0.55 * top)[:, None]).reshape(-1)
        self.film_ob = FX.new_object("v4_cond_film_shell", F.col, LQ.face_material("v4_cond_film", 0.50, tint=tuple(np.array(LQ.LIQUID_RGB) * 1.3), strength=0.8))
        self.film_ob.visible_glossy = False

    def build_hotwell(self):
        """The hotwell: liquid medium (one blue, drifting soft pattern), its cut face and its top surface, and a packed crowd of liquid molecules in a thin slice."""
        c = FL.COND
        F = self.F
        hw = c["width"] / 2
        self.hw = dict(x0=c["xc"] - hw + 0.05, x1=c["xc"] + hw - 0.05, y0=c["ycut"], y1=c["ycut"] + c["length"] - 0.3,
                       z0=c["hotwell_z"] + 0.10, z1=c["hotwell_z"] + 0.10 + c["hotwell_h"])
        self.liq = LQ.Liquid(F.A, "hotwell", sigma=0.45, emit=0.012, noise_scale=0.9, noise_amp=0.5, face_alpha=0.10, stretch=(1.0, 1.0, 0.5))
        for ob in (self.liq.vol, self.liq.face, self.liq.bub):
            link_recv(F.A, ob)
        self.edge = FX.Layer("cond_water_edge", strength=3.0, col=F.col)
        # packed liquid crowd: blue noise at about 3.9 radii, only in a thin slice behind the cut face
        self.Rl = 0.10 * FL.CROWD_SCALE * 1.4
        rng = np.random.default_rng(7)
        h = self.hw
        lo = np.array([h["x0"] + 0.3, c["ycut"] + 0.25, h["z0"] + 0.18])
        hi = np.array([h["x1"] - 0.3, c["ycut"] + 1.05, h["z1"] - 0.22])
        pts = FL.packed_points(rng, (lo, hi), FL.LIQ_PACK_BOIL * self.Rl, lambda q: np.ones(len(q), bool), None, n_try=30000, n_max=400)
        self.P0 = pts
        self.hw_rank = rng.random(len(pts))
        self.par = FL.Particles(len(pts), 17)
        self.hw_ob = FX.new_object("crowd_hotwell", FX.fx_collection(), FX.molecule_material("h2o_crowd_hotwell", emit=0.55, rough=0.55))

    def hotwell_frame(self, rec, fx, cam, fade):
        h = self.hw
        lq = self.liq
        eu, ev, ez = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
        org = np.array([h["x0"], h["y0"], h["z0"]])
        Vv, Fv = LQ.box_mesh(org, eu, ev, ez, (0.0, h["x1"] - h["x0"]), (0.0002, h["y1"] - h["y0"]), (0.0, h["z1"] - h["z0"]))
        lq.set_volume(Vv, Fv)
        # cut face (front) and top surface in one mesh: vertex value 'a' sets the opacity (the surface is more visible than the face)
        yf = h["y0"] + 0.00012
        Vf = np.array([[h["x0"], yf, h["z0"]], [h["x1"], yf, h["z0"]], [h["x1"], yf, h["z1"]], [h["x0"], yf, h["z1"]],
                       [h["x0"], h["y0"], h["z1"]], [h["x1"], h["y0"], h["z1"]], [h["x1"], h["y1"], h["z1"]], [h["x0"], h["y1"], h["z1"]]])
        Ff = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.int32)
        lq.set_face(Vf, Ff, np.array([1, 1, 1, 1, 3.5, 3.5, 3.5, 3.5], float) * fade)
        # the bright line of the water level on the cut face
        e0, e1 = h["z1"] - 0.05, h["z1"] + 0.015
        Ve = np.array([[h["x0"], yf + 0.0001, e0], [h["x1"], yf + 0.0001, e0], [h["x1"], yf + 0.0001, e1], [h["x0"], yf + 0.0001, e1]])
        col = np.tile(np.r_[0.80, 0.92, 1.0, 1.0], (4, 1))
        self.edge.fill(Ve, np.array([[0, 1, 2], [0, 2, 3]], np.int32), col, np.array([0.9, 0.9, 0.0, 0.0]) * fade)
        ctr = np.array([0.5 * (h["x0"] + h["x1"]), 0.5 * (h["y0"] + h["y1"]), 0.5 * (h["z0"] + h["z1"])])
        dist = float(np.linalg.norm(cam - ctr))
        half = 0.5 * (h["y1"] - h["y0"]) + 6.0
        LQ.set_volume_range(max(dist - half, 0.5), dist + half, samples=64)
        lq.drift(np.array([0.0, 0.0, 0.0]))
        # packed crowd: slow thermal jiggle, the hotwell fills while the steam condenses (all there when the camera settles on it)
        par = self.par
        n = len(self.P0)
        a = 0.3
        ph = 2.0 * math.pi * FL.agit_freq(a) * rec["t"]
        P = self.P0 + FL.jiggle(par.jph[:n], ph, float(FL.agit_amp(a)) * 2.0 * self.Rl)
        R = FX.rodrigues(par.axes[:n], par.ang0[:n] + par.spin[:n] * 0.9 * rec["t"] * FL.agit_tumble(a))
        g = np.clip((float(fx.get("tt", 99.0)) - 0.6) / 1.2 * 1.5 - self.hw_rank * 0.5, 0.0, 1.0)
        V, Fm, Cc = FX.molecule_mesh(P, self.Rl * par.size[:n] * fade * g, R, 0.5, subdiv=2, sides=8)
        self.hw_ob.hide_render = False
        FX.set_mesh(self.hw_ob, V, Fm, {"col": (Cc, "FLOAT_COLOR")})

    def frame(self, rec, fx, cam, fade=1.0):
        self.water.hide_render = False
        self.steel.hide_render = False
        tt = float(fx.get("tt", 99.0))
        on = float(FL.smoothstep((tt - 0.8) / 1.6))                      # the film builds up while the steam arrives at the tubes
        FX.set_mesh(self.film_ob, self.film_V, self.film_F, {"a": (self.film_A0 * on * fade, "FLOAT")}, smooth=True)
        self.film_ob.hide_render = on <= 0.004
        self.hotwell_frame(rec, fx, cam, fade)
        self.drops_frame(rec, fx, fade)

    LIQ_TINT = np.array([0.55, 0.80, 1.0], np.float32)

    def tube_top(self, xq):
        """z of the top of the highest tube of the column nearest to xq, and its x."""
        d = np.abs(self.tx[None, :] - np.asarray(xq)[:, None])
        j = np.argmin(d + 5.0 * (self.tz[None, :] < self.tz.max() - 0.01), axis=1)
        return self.tx[j], self.tz[j]

    def drops_frame(self, rec, fx, fade):
        """Condensate: liquid molecules sliding on the tubes of the top row (the film) and drops falling from the bottom of the banks into the hotwell. They
        appear when the steam arrives at the tubes (shot time) and are a function of the video time only."""
        c = FL.COND
        tt = float(fx.get("tt", 99.0))
        on = float(FL.smoothstep((tt - 1.6) / 1.2))
        if on <= 0.004:
            self.drops.hide_render = True
            self.film.hide_render = True
            return
        t = rec["t"]
        z_b = float(self.tz.min()) - 0.1
        z_h = c["hotwell_z"] + 0.1 + c["hotwell_h"]
        fall = 2.8
        ph = (self.d_ph + t / 3.4) % 1.0
        tau = ph * fall
        z = z_b - 0.5 * (2.0 * (z_b - z_h) / fall ** 2) * tau ** 2
        P = np.stack([self.d_x, self.d_y, z], axis=1)
        rr = 0.19 * FL.CROWD_SCALE * self.d_par.size
        vis = on * fade * FL.smoothstep((z - z_h) / 0.3)
        R = FX.rodrigues(self.d_par.axes, self.d_par.ang0 + self.d_par.spin * 0.9 * t)
        V, Fm, Cc = FX.molecule_mesh(P, rr * vis, R, 0.5, subdiv=2, sides=8, tint=self.LIQ_TINT)
        self.drops.hide_render = False
        FX.set_mesh(self.drops, V, Fm, {"col": (Cc, "FLOAT_COLOR")})
        # film: liquid molecules sitting on the upper half of the top-row tubes, creeping around the tube
        top_x = np.unique(np.round(self.tx[self.tz > self.tz.max() - 0.01], 3))
        n = 80
        k = np.arange(n)
        xi = top_x[(k * 7) % len(top_x)]
        ang = (0.35 + 0.55 * ((k * 0.618) % 1.0) + 0.04 * np.sin(0.6 * t + k)) * math.pi
        r_o = FL.COND_SYM_OD / 2 + 0.03
        yy = c["ycut"] + 0.25 + 1.0 * ((k * 0.381) % 1.0)
        Pf = np.stack([xi + r_o * np.cos(ang), yy, self.tz.max() + r_o * np.sin(ang)], axis=1)
        Rf = FX.rodrigues(self.f_par.axes[:n], self.f_par.ang0[:n] + self.f_par.spin[:n] * 0.9 * t)
        V, Fm, Cc = FX.molecule_mesh(Pf, 0.10 * FL.CROWD_SCALE * self.f_par.size[:n] * on * fade, Rf, 0.5, subdiv=2, sides=8, tint=self.LIQ_TINT)
        self.film.hide_render = False
        FX.set_mesh(self.film, V, Fm, {"col": (Cc, "FLOAT_COLOR")})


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
    c_ = FL.COND
    if not hasattr(self, "st_xy"):                       # film v4 (8d): same depth as the tubes (slice behind the cut), the column of a tube of the top row
        xs = q[:, 0].copy()
        gap = np.abs(xs - c_["xc"]) < c_["lane"] / 2 + 0.5
        xs[gap] = c_["xc"] + np.where(xs[gap] >= c_["xc"], 1.0, -1.0) * (c_["lane"] / 2 + 0.7)
        cx, cz = self.tube_top(xs)
        ys = c_["ycut"] + 0.25 + 1.0 * ((np.arange(n) * 0.618034) % 1.0)
        self.st_xy = (cx, ys, cz + FL.COND_SYM_OD / 2 + 0.55 * 0.25 * FL.CROWD_SCALE)
    cx, ys, z_hit = self.st_xy
    q = np.stack([cx, ys], axis=1)
    z_bot = float(z_hit.max())
    H = z_top - z_bot
    dz = (hero_pos[2] - hz_ref) * (1.0 + e0)                   # the hero goes down (negative), so does the crowd
    z = z_top - ((z_top - z0) - dz) % H
    a_h, ph, pt = ag
    Rc = 0.25 * FL.CROWD_SCALE
    P = np.stack([q[:, 0], q[:, 1], z], axis=1) + FL.jiggle(par.jph[:n], ph, float(FL.agit_amp(a_h)) * 2.0 * 0.25)
    fade_z = FL.smoothstep((z - z_hit) / 0.35) * FL.smoothstep((z_top - z) / 0.8)       # the molecule shrinks into the film in the last 35 cm above its tube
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


# ---------------------------------------------------------------------------
# Film v4, spec section 7: the steam generator cutaway, water cut by the same plane as the steel
# ---------------------------------------------------------------------------
class SGWater:
    """Film v4 (spec 7), steam generator in cut: the secondary water of the whole shell, from the tubesheet up to the normal water level, cut by the same
    plane as the steel (the front of the volume IS the cut plane), with a translucent cut face and a meniscus line at the level. Above the level the
    steam space stays empty. Inside the wrapper the boiling shows as small random bubbles (smaller than the tube pitch, no grid, symbolic positions in
    depth) that get more numerous with the height as the 1D void fraction of the bundle. The v3 hero and crowd (behind the plane) are left as they are."""

    N_CAND = 21000                  # bubble candidates (uniform in the wrapper): a candidate is shown when the local void fraction exceeds its threshold
    M_DEPTH = 0.13                  # bubbles live in the first 13 cm behind the cut face (clear water in front of the tube pocket)

    def __init__(self, F):
        import json
        import nuclear as N
        import build_loop as BL
        self.F = F
        A = F.A
        self.d = d = N.sg_dims()
        self.C, self.NRM, self.ELL = np.array(N.SG_C), np.array(N.NRM), np.array(N.ELL)
        sg = json.load(open(A.os.path.join(A.ROOT, "out", "secondary1d.json")))["sg"]
        self.z_tab, self.void_tab = np.array(sg["z_m"]), np.array(sg["void_fraction"])
        self.z_boil = float(sg["boiling_starts_z_m"])
        self.z_ts = float(BL.SG_Z_TS1)
        self.z_level = float(d["z_level"])
        self.cone = (float(BL.SG_Z_CONE0), float(BL.SG_Z_CONE1))
        zb = float(sg["boiling_starts_z_m"])
        zh = float(d["z_deck"]) - 0.06
        vt = np.interp(np.linspace(zb, zh, 9), self.z_tab, self.void_tab)
        stops = [(float(u), float(v / vt.max())) for u, v in zip(np.linspace(0.0, 1.0, 9), vt)]
        self.liq = LQ.Liquid(A, "sg", sigma=SG_SIGMA, emit=SG_SIGMA * SG_EMIT_RATIO, noise_scale=0.9, noise_amp=0.30, face_alpha=0.10, face_strength=0.7,
                             stretch=(1.0, 1.0, 0.5), milk=(zb, zh, stops, SG_MILK))
        for ob in (self.liq.vol, self.liq.face, self.liq.bub):
            link_recv(A, ob)
        rng = np.random.default_rng(57)
        self.z_hi = float(d["z_deck"]) - 0.06
        self.r_in_w = d["r_w_in"] - 0.05
        n = self.N_CAND
        self.b_n = rng.uniform(-self.r_in_w, self.r_in_w, n)
        self.b_z = rng.uniform(self.z_boil, self.z_hi, n)
        self.b_m = rng.uniform(0.004, self.M_DEPTH, n)
        self.b_t = rng.uniform(0.0, 1.0, n)
        self.b_u = rng.uniform(0.0, 1.0, n)

    def r_in(self, z):
        z = np.asarray(z, float)
        return np.interp(z, [self.cone[0], self.cone[1]], [self.d["r_low_in"], self.d["r_up_in"]])

    def void(self, z):
        return np.interp(z, self.z_tab, self.void_tab)

    def W(self, n, m, z):
        return self.C + self.NRM * np.asarray(n)[..., None] + self.ELL * np.asarray(m)[..., None] + np.array([0.0, 0.0, 1.0]) * np.asarray(z)[..., None]

    def shell_mesh(self, inset=0.03, n_th=36):
        """Closed half-shell of revolution, from the tubesheet to the water level, with the cut plane as its flat side (m = 0.0003)."""
        zs = np.unique(np.r_[np.linspace(self.z_ts + 0.02, self.z_level, 40), self.cone])
        zs = zs[(zs >= self.z_ts + 0.02) & (zs <= self.z_level)]
        th = np.linspace(0.0, math.pi, n_th)
        V, F = [], []
        for z in zs:
            r = float(self.r_in(z)) - inset
            for t in th:
                V.append(self.W(r * math.cos(t), max(r * math.sin(t), 0.0003), z))
        K = len(th)
        for i in range(len(zs) - 1):
            for j in range(K - 1):
                a, b = i * K + j, i * K + j + 1
                c, d_ = (i + 1) * K + j, (i + 1) * K + j + 1
                F += [[a, b, d_], [a, d_, c]]
            a, b = i * K, i * K + K - 1                      # flat side, in the cut plane
            c, d_ = (i + 1) * K, (i + 1) * K + K - 1
            F += [[a, c, d_], [a, d_, b]]
        for i, flip in ((0, True), (len(zs) - 1, False)):    # bottom and top caps (fans on the plane side point)
            for j in range(1, K - 1):
                tri = [i * K, i * K + j, i * K + j + 1]
                F.append(tri[::-1] if flip else tri)
        V = np.array(V)
        F = np.array(F, np.int32)
        cen = V.mean(0)                                      # orient the faces outwards (positive signed volume)
        vol = np.einsum("ij,ij->i", V[F[:, 0]] - cen, np.cross(V[F[:, 1]] - cen, V[F[:, 2]] - cen)).sum()
        if vol < 0:
            F = F[:, ::-1].copy()
        return V, F

    def hide(self):
        self.liq.hide()

    def frame(self, rec, fx, cam):
        lq = self.liq
        V, Fm = self.shell_mesh()
        lq.set_volume(V, Fm)
        # translucent cut face over the water, a little brighter in a band under the level (the surface of the water seen edge on)
        zs = np.array([self.z_ts + 0.02, self.z_level - 0.35, self.z_level - 0.04, self.z_level])
        al = np.array([1.0, 1.0, 2.2, 0.0])
        Vf, Ff, Af = [], [], []
        for z, a in zip(zs, al):
            r = float(self.r_in(z)) - 0.03
            Vf += [self.W(-r, 0.00012, z), self.W(r, 0.00012, z)]
            Af += [a, a]
        for i in range(len(zs) - 1):
            Ff += [[2 * i, 2 * i + 1, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 2]]
        lq.set_face(np.array(Vf), np.array(Ff, np.int32), np.array(Af))
        # volume depth range of the frame: from the nearest to the farthest point of the water along the view axis
        tgt = np.array(rec["tgt"], float)
        f = tgt - cam
        f /= np.linalg.norm(f)
        corners = np.array([self.W(sn * self.d["r_up_in"], sm * self.d["r_up_in"], z) for sn in (-1, 1) for sm in (0, 1) for z in (self.z_ts, self.z_level)])
        dep = (corners - cam) @ f
        LQ.set_volume_range(max(float(dep.min()) - 0.3, 0.05), float(dep.max()) + 0.3, samples=160)
        # no individual bubble in the wide cutaway (spec 1, round 2): 1 to 2 px specks read as noise. The void fraction shows as the milky gradient of the
        # water (medium_material, milk). Drift: the noise pattern rises slowly with the height (video time).
        lq.drift((0.0, 0.0, -0.18 * float(rec["t"])))
        lq.bub.hide_render = True


def LQ_smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)
