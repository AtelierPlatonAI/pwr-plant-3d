"""Film v2: per-frame visual effects of plan.json (rec["fx"]) drawn on top of the plant scene by animate.py.

FilmFX.frame(rec) hides every effect object, applies the "world" the shot needs (which scene objects are hidden or ghosted) and draws the
effect of the shot: loops (wide shots), crowd + hero (follows), subchannel, fuel 1D block, HP stage boxes, relay scenes, CFD moments.
Everything is a pure function of the frame record (no state carried between frames except cached geometry), so any frame range can be
rendered by any Blender instance. Code and comments in English.
"""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Vector

import common as C
import flow as FL
import fx as FX

HEAT = FX.lin(FX.HEAT)
FIELD_STOPS = ["#1E4E5C", "#2A9D8F", "#E9C46A", "#F4A261", "#F08A4B", "#FFF1D6"]       # field palette of the page cards (spec round 2)
ZIRCALOY = "#9AA4AF"                                                                    # silver-grey cladding
PELLET_RAMP = [(1253.0, "#FFF6D8"), (1030.0, "#FFD27A"), (800.0, "#F4A261"), (640.0, "#E0602A"), (538.0, "#8A2A12")]
VESSEL_PARTS = ("barrel", "cherenkov", "fuel", "fuel_nozzles", "guide_tubes", "head", "lower_core_plate", "lower_support",
                "outlet_insert", "upper_core_plate", "upper_support", "vessel")
TOWER_KEEP = ("tower_shell_kept", "tower_shell_removable")
RAD = FL.ZONE_RAD            # inner radius (m) of the flow volume per molecule segment (0 where the segment is an equipment without a crowd volume)


def smooth(x):
    return FX.smoothstep(x)


def pellet_color(t):
    ts = [p[0] for p in PELLET_RAMP][::-1]
    cs = [FX.lin(p[1]) for p in PELLET_RAMP][::-1]
    t = min(max(t, ts[0]), ts[-1])
    for i in range(len(ts) - 1):
        if t <= ts[i + 1]:
            w = (t - ts[i]) / (ts[i + 1] - ts[i])
            return cs[i] * (1 - w) + cs[i + 1] * w
    return cs[-1]


def field_color(u):
    return FX.ramp_color(u, [(i / (len(FIELD_STOPS) - 1), c) for i, c in enumerate(FIELD_STOPS)])


def field_colors(u):
    return np.array([field_color(x) for x in u], np.float32)


def ghost_material(name="v2_ghost", strength=0.5, lo=0.06, hi=0.55, color="#9FC3D6"):
    """Fresnel ghost of the equipment shell: rim glow, almost transparent inside (dithered)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    mp = nt.nodes.new("ShaderNodeMapRange")
    mp.inputs["From Min"].default_value, mp.inputs["From Max"].default_value = 0.0, 1.0
    mp.inputs["To Min"].default_value, mp.inputs["To Max"].default_value = lo, hi
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*FX.lin(color), 1.0)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Fresnel"], mp.inputs["Value"])
    nt.links.new(mp.outputs["Result"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    m.surface_render_method = "DITHERED"
    return m


class FlowCrowd:
    """Crowd of H2O molecules of the same flow as the hero, on a molecule track (spec v3 R1, R2, R3, R5).

    Each molecule follows the hero's own trajectory with a time offset (so it moves at the local 1D speed in every segment), a speed spread of
    +-10 %, a slow lateral wander and the jiggle of its agitation. It lives in the half of the fluid volume facing away from the camera
    (the cut-away), strictly inside the inner wall (full molecule extent plus jiggle). The positions come from flow.track_crowd, the same code
    as the checks."""

    def __init__(self, tag, n_max=700, seed=3):
        self.par = FL.Particles(n_max, seed)
        self.ob = FX.new_object(f"crowd_{tag}", FX.fx_collection(), FX.molecule_material(f"h2o_crowd_{tag}", emit=0.27, rough=0.55))
        self.n_max = n_max
        self.last = None

    def update(self, track, sim, sref, w_tau, R_h, dens, hero_pos, cam, ag, t, rad_fn, fade=1.0, lum=0.2):
        n = int(self.n_max * dens)
        self.last = None
        if n < 3 or fade <= 0.004:
            self.ob.hide_render = True
            return
        a, ph, pt = ag
        cr = FL.track_crowd(self.par, n, track, sim, sref, w_tau, rad_fn, R_h, cam, hero_pos, a, ph, t)
        P = cr["P"]
        R_c = cr["R_c"]
        keep = cr["ok"] & FL.clear_line(P, cam, hero_pos, R_h * 4.8) & (np.linalg.norm(P - hero_pos, axis=1) > R_h * 5.5)
        ii = np.nonzero(keep)[0]
        self.last = dict(P=P[ii], C=cr["C"][ii], s=cr["s"][ii], rl=cr["rl"][ii], mol_r=cr["R_c"] * FL.H2O_EXT, jig=cr["jig"][ii], R_c=R_c, margin=cr["margin"])
        if len(ii) == 0:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        par = self.par
        R = FX.rodrigues(par.axes[ii], par.ang0[ii] + par.spin[ii] * 0.9 * pt)
        V, F, Cc = FX.molecule_mesh(P[ii], R_c * par.size[ii] * fade, R, lum, subdiv=2, sides=8)
        FX.set_mesh(self.ob, V, F, {"col": (Cc, "FLOAT_COLOR")})


class FilmFX:
    def __init__(self, A):
        self.A = A
        self.ST = A.ST
        self.TR = A.TRACKS
        self.col = FX.fx_collection()
        self.heroes = {n: FX.Hero(n) for n in ("m1", "m2", "m3")}
        self.crowd = FlowCrowd("track")
        self.hero_jph = {n: np.random.default_rng(40 + i).uniform(0, 2 * math.pi, (1, 3, 3)) for i, n in enumerate(("m1", "m2", "m3"))}
        self.loops = None
        self.ghost = ghost_material()
        self.ghost_weak = ghost_material("v2_ghost_weak", 0.15, 0.01, 0.14)
        self.ghost_strong = ghost_material("v2_ghost_strong", 0.9, 0.10, 0.85)
        self.mode = None
        self.hidden = []
        self.swapped = []
        self.cache = {}
        self.cfd = {}
        self.fuel = None
        self.stages = None
        self.pre_hidden = set()

    # ------------------------------------------------------------------
    # World handling: object-level hides and ghosts (collection level is handled by animate.set_profile)
    # ------------------------------------------------------------------
    def restore(self):
        for ob in self.hidden:
            ob.hide_render = False
        for ob, mats in self.swapped:
            ob.data.materials.clear()
            for m in mats:
                ob.data.materials.append(m)
        self.hidden, self.swapped = [], []

    def hide(self, ob):
        if ob.name in self.pre_hidden or ob.hide_render:
            return
        ob.hide_render = True
        self.hidden.append(ob)

    def ghostify(self, ob, weak=False, strong=False):
        if ob.type != "MESH":
            return
        self.swapped.append((ob, [m for m in ob.data.materials]))
        ob.data.materials.clear()
        ob.data.materials.append(self.ghost_weak if weak else (self.ghost_strong if strong else self.ghost))

    def base_objects(self):
        """Objects of loop 1 (no module collection): vessel, internals, pipes, SG, pump."""
        out = []
        for ob in bpy.data.objects:
            if ob.type != "MESH":
                continue
            names = [c.name for c in ob.users_collection]
            if not any(n.startswith(("nuclear_", "turbine_", "site_", "plant_", "recv_")) for n in names) or names == ["plant_interior_receivers", "recv_nuclear", "Scene Collection"]:
                out.append(ob)
        return out

    def apply_mode(self, mode):
        D = bpy.data.objects
        if mode == "sub":
            o = D.get("fuel_rods")
            if o is not None:
                self.hide(o)
        elif mode == "fuel1d":
            for nm in ("fuel_pellets_cut", "fuel_cladding_cut"):
                if D.get(nm) is not None:
                    self.hide(D[nm])
            if D.get("fuel_rods") is not None:
                self.ghostify(D["fuel_rods"], weak=True)
        elif mode == "hp1d":
            keep = ("rotor_hp", "stator_vanes_hp", "hp_casing")
            for ob in D:
                if ob.type != "MESH":
                    continue
                cols = [c.name for c in ob.users_collection]
                if any(c.startswith("turbine_") for c in cols) and ob.name not in keep and not ob.name.startswith(("fx_", "v2_")):
                    self.hide(ob)
            if D.get("hp_casing") is not None:
                self.ghostify(D["hp_casing"])
        elif mode in ("hall", "cond"):
            # cut-away of the turbine hall seen from above: no frame, columns, crane or deck rails in front of the secondary circuit
            for nm in ("hall_frame", "bridge_crane", "deck_columns_rails", "hall_exterior_equipment", "turbine_pedestal"):
                if D.get(nm) is not None:
                    self.hide(D[nm])
            if mode == "hall":
                # the pipes that hold the molecule read as glass: the molecule and its crowd are seen INSIDE the real pipe (R2, R4)
                for nm in ("steam_piping", "msr_shells", "msr_nozzles", "msr_chevron_plates"):
                    if D.get(nm) is not None:
                        self.ghostify(D[nm], strong=(nm == "steam_piping"))
            if mode == "cond":
                for nm in os.environ.get("HIDE_EXTRA", "").split(","):
                    if nm and D.get(nm) is not None:
                        self.hide(D[nm])
                for nm in ("operating_deck", "hall_floor", "turbine_pedestal", "condenser_plates", "steam_piping", "msr_shells", "msr_supports", "msr_nozzles",
                           "msr_chevron_plates", "msr_reheater_tubes", "heater_shells", "feedwater_piping", "feedwater_equipment", "cw_pipes", "condenser_hotwell_water", "heater_tubes_hp", "heater_tubes_lp"):
                    if D.get(nm) is not None:
                        self.hide(D[nm])
                for nm in ("tower_columns_kept", "tower_columns_removable", "tower_basin_concrete", "tower_shell_kept", "tower_shell_removable",
                           "tower_eliminators", "tower_fill_modules", "tower_fill_insert_neighbors", "tower_supports", "tower_nozzles"):
                    if D.get(nm) is not None:
                        self.ghostify(D[nm], weak=True)
                if D.get("condenser_shells") is not None:
                    self.ghostify(D["condenser_shells"], strong=True)          # the shell reads as glass around the tube bundle
                for nm in ("lp_outer_casing", "lp_outer_casing.001", "lp_outer_casing.002"):
                    if D.get(nm) is not None:
                        self.ghostify(D[nm], weak=True)
        elif mode == "fillz":
            for nm in ("tower_fill_insert_neighbors", "fill_insert_plates", "fill_insert_sheet_18", "fill_insert_sheet_19", "fill_insert_sheet_20"):
                if D.get(nm) is not None:
                    self.ghostify(D[nm], weak=True)
        elif mode == "cfd_vessel":
            for ob in self.base_objects():
                if ob.name in VESSEL_PARTS:
                    self.ghostify(ob)
                else:
                    self.hide(ob)
            for nm in ("fuel_cladding_cut", "fuel_pellets_cut", "fuel_rods", "fuel_spacer_grid"):
                if D.get(nm) is not None:
                    self.hide(D[nm])
        elif mode == "cfd_tower":
            for ob in D:
                if ob.type != "MESH":
                    continue
                cols = [c.name for c in ob.users_collection]
                if any(c.startswith("site_") for c in cols):
                    if ob.name == "tower_shell_kept":
                        self.ghostify(ob, strong=True)
                    else:
                        self.hide(ob)

    def begin(self):
        for ob in self.col.objects:
            ob.hide_render = True

    # ------------------------------------------------------------------
    def frame(self, rec):
        fx = rec["fx"]
        kind = fx["kind"]
        cam = np.array(rec["cam"], float)
        mode = {"sub": "sub", "fuel1d": "fuel1d", "hp1d": "hp1d", "fuelctx": "normal"}.get(kind, "normal")
        if fx.get("world"):
            mode = fx["world"]
        if kind == "cfd":
            mode = "cfd_" + fx["zone"]
        if mode != self.mode:
            self.restore()
            self.apply_mode(mode)
            self.mode = mode
        self.begin()
        fn = getattr(self, "k_" + kind, None)
        if fn is not None:
            fn(rec, fx, cam)

    # ------------------------------------------------------------------
    # heroes
    # ------------------------------------------------------------------
    def fh(self, rec):
        return rec["kdist"] * 36.0 / rec["lens"]

    def rad_at_s(self, name, s):
        """Inner radius of the flow volume at arclength s (array) of the molecule track (0 where the segment is an equipment, not a pipe)."""
        tr = self.TR[name]
        i = np.clip(np.searchsorted(tr.s, s), 0, len(tr.s) - 1)
        names = [sg["name"] for sg in tr.segments]
        rad = np.array([RAD[name].get(nm, 0.0) for nm in names])
        return rad[tr.segidx[i]]

    def seg_radius(self, name, sim):
        tr = self.TR[name]
        return RAD[name].get(tr.segments[tr.seg_at(sim)]["name"], 0.0)

    def hero_jiggle(self, name, R, ag):
        """Offset (m) of the hero from its mean position: the jiggle of its agitation (smooth, band limited)."""
        a, ph, _pt = ag
        return FL.jiggle(self.hero_jph[name], ph, float(FL.agit_amp(a)) * 2.0 * R)[0]

    def draw_heroes(self, rec, cam, only=None, scale_k=0.0108, ring_t=None, cap=True, lift=0.0, R_world=None, ag=None, ring_const=0.0):
        """Heroes. R_world (m) is the fixed world size of the molecule of the zone (R3); without it the hero is a beacon of fixed screen size
        (wide shots: the 'we are here' marker). ag = (a, jiggle phase, tumble phase) of the agitation (R5)."""
        fh = self.fh(rec)
        for m in rec["mols"]:
            if only and m["id"] not in only:
                continue
            tr = self.TR[m["id"]]
            sim = m["sim"]
            pos = np.array(tr.pos(sim))
            vis = m["vis"] * m.get("born", 1.0)
            if vis <= 0.004:
                continue
            if R_world is not None:
                R = R_world
            else:
                R = scale_k * fh * (0.55 if m.get("lap") else 1.0)
                rl = self.seg_radius(m["id"], sim) if cap and not m.get("lap") else 0.0
                if rl > 0.0:
                    R = min(R, 0.29 * rl)
            t_rot = rec["t"]
            if ag is not None:
                pos = pos + self.hero_jiggle(m["id"], R, ag)
                t_rot = ag[2]
            halo_r = max(3.0 * R, 0.02 * fh)
            ring = ring_const * vis
            ring_r, ring_w = max(4.0 * R, 0.025 * fh), max(0.12 * R, 0.0012 * fh)
            if ring_t is not None:
                tt = ring_t
                ring = min(smooth(tt / 0.3), 1.0 - smooth((tt - 1.4) / 0.5)) if 0 <= tt < 2.0 else 0.0
                ring_r = max(4.0 * R, 0.03 * fh)
                ring_w = max(0.12 * R, 0.0012 * fh)
            h = self.heroes[m["id"]]
            h.update(pos, R * min(1.0, vis * 1.5), tr.temp_at(sim), cam, t=t_rot, ring=ring, halo=vis, halo_scale=halo_r / R,
                     ring_lift=1.0, ring_scale=ring_r / R, ring_w=ring_w)

    # ------------------------------------------------------------------
    # kinds
    # ------------------------------------------------------------------
    def k_none(self, rec, fx, cam):
        pass

    def k_loops(self, rec, fx, cam):
        if self.loops is None:
            self.loops = FX.Loops(FX.circuit_paths(self.A.ROOT, self.TR), strength=3.6)
        alpha = fx.get("alpha", 1.0)
        if alpha > 0.004:
            self.loops.update(cam, rec["lens"], fx.get("active"), frac=fx.get("frac"), px={"primary": 11.0, "secondary": 26.0, "cooling": 26.0}, dim=0.5 * alpha, lift=0.012, alpha=alpha)
        else:
            for l in self.loops.layers.values():
                l.hide()
        # the heroes are small beacons in the wide shots
        self.draw_heroes(rec, cam, scale_k=0.0042, cap=False)

    def k_crowd(self, rec, fx, cam):
        hero = fx["hero"]
        ms = [m for m in rec["mols"] if m["id"] == hero]
        if not ms:
            return
        m = ms[0]
        tr = self.TR[hero]
        sim = m["sim"]
        R = fx["R"]
        ag = fx["ag"]["hero"]
        hero_pos = np.array(tr.pos(sim)) + self.hero_jiggle(hero, R, ag)
        ring_t = fx["tt"] if fx["u"] < 0.5 and fx["shot"] in ("prim_b1", "sec_b1", "cool_b1", "prim_b2") else None
        # a molecule at its true size is tiny in the wide views: a thin ring stays on it as a locator (never a line along its path)
        self.draw_heroes(rec, cam, only=(hero,), ring_t=ring_t, R_world=R, ag=ag, ring_const=0.85 if R < 0.006 * self.fh(rec) else 0.0)
        self.crowd.last = None
        if fx.get("dens", 1.0) > 0:
            self.crowd.update(tr, sim, fx["sref"], fx["wt"], R, fx.get("dens", 1.0), hero_pos, cam, ag, rec["t"], lambda ss_: self.rad_at_s(hero, ss_), fade=m["vis"])

    # --- rod frame ----------------------------------------------------
    def rod_frame(self):
        if "fm" not in self.cache:
            fm = bpy.data.objects["fuel_insert_frame"].matrix_world.copy()
            self.cache["fm"] = fm
        return self.cache["fm"]

    def k_fuelctx(self, rec, fx, cam):
        pass

    # --- subchannel ---------------------------------------------------
    def k_sub(self, rec, fx, cam):
        fm = self.rod_frame()
        O = np.array(fm.translation)
        P_ = 0.0125984
        r_o, r_g = 0.004572, 0.00612
        tgt = np.array(rec["tgt"])
        key = ("sub", fx["shot"])
        W_ = lambda p: np.array(fm @ Vector(p))
        if key not in self.cache:
            fdir = tgt - cam
            right = np.cross(fdir / np.linalg.norm(fdir), [0, 0, 1.0])
            tw = np.array(fm.to_3x3() @ Vector((-1.0, 1.0, 0.0)))
            tw = tw / np.linalg.norm(tw) * (1 if tw @ right > 0 else -1)
            hero_xy = O[:2] + tw[:2] * 0.0024
            gts = {(1.5, 1.5), (0.5, 3.5), (3.5, 0.5), (3.5, 3.5)}
            rods = []
            for ia in range(-3, 8):
                for ib in range(-3, 8):
                    a, b = ia - 0.5, ib - 0.5
                    if a < -1.5 or b < -1.5 or a > 3.5 or b > 3.5 or a + b < -0.5:
                        continue
                    rods.append((a * P_, b * P_, r_g if (a, b) in gts else r_o))
            rods = np.array(rods + [(-0.5 * P_, -0.5 * P_, r_o)])
            hero0 = np.array([hero_xy[0], hero_xy[1], tgt[2] - Z_SUB])
            seg = hero0[:2] - cam[:2]
            segl = np.linalg.norm(seg)
            keep_n, keep_g = [], []
            for rx, ry, rr in rods[:-1]:
                c = W_((rx, ry, 0.0))[:2]
                tpar = float((c - cam[:2]) @ seg) / segl ** 2
                perp = np.linalg.norm(c - (cam[:2] + seg * min(max(tpar, 0), 1)))
                if tpar < 1.0 and perp < rr + 0.0016:
                    continue
                (keep_g if rr > r_o + 1e-6 else keep_n).append((rx, ry, rr))
            src = bpy.data.objects["fuel_rods"]
            mats = list(src.data.materials)
            cv, cf = FX.unit_cylinder(40)
            obs = []
            for lst, mt in ((keep_n, mats[0]), (keep_g, mats[1] if len(mats) > 1 else mats[0])):
                if not lst:
                    continue
                V, F = [], []
                for i, (rx, ry, rr) in enumerate(lst):
                    loc = cv * np.array([rr, rr, 1.2]) + np.array([rx, ry, -0.6])
                    V.append(np.array([W_(p) for p in loc]))
                    F.append(cf + i * len(cv))
                ob = FX.new_object("v2_rods", self.col, mt, shadow=True)
                FX.set_mesh(ob, np.concatenate(V), np.concatenate(F))
                obs.append(ob)
                for rc in (self.A.ST["recv_all"], self.A.ST["recv"]["nuclear"]):
                    if ob.name not in rc.objects:
                        rc.objects.link(ob)
            R_o = 0.0013
            hz_local = hero0[2] - O[2]
            hxy_local = np.array(fm.inverted() @ Vector(hero0))[:2]

            def accept(q):
                ok = (q[:, 0] + q[:, 1]) / math.sqrt(2) >= -P_ / math.sqrt(2) + 0.0011
                ok &= (q[:, 0] + q[:, 1]) / math.sqrt(2) <= -P_ / math.sqrt(2) + 0.030
                for rx, ry, rr in rods:
                    ok &= np.hypot(q[:, 0] - rx, q[:, 1] - ry) > rr + 0.0007
                ok &= np.linalg.norm(q - np.array([hxy_local[0], hxy_local[1], hz_local]), axis=1) > 0.0017 * 8.0
                return ok
            crowd = FX.Crowd("sub", (-0.026, -0.026, -0.090), (0.036, 0.036, 0.006), 520, accept, flow=(0, 0, 1), seed=3, min_dist=R_o * 3.6)
            crowd.P0 = np.array([W_(p) for p in crowd.P0])
            crowd.lo, crowd.hi = np.array([0, 0, O[2] - 0.090]), np.array([0, 0, O[2] + 0.006])
            self.cache[key] = dict(obs=obs, crowd=crowd, tw=tw, hero_xy=hero_xy, R_o=R_o)
        c = self.cache[key]
        for ob in c["obs"]:
            ob.hide_render = False
        c["crowd"].ob.hide_render = False
        ms = [m for m in rec["mols"] if m["id"] == "m1"]
        if not ms:
            return
        m = ms[0]
        tr = self.TR["m1"]
        hz = tr.pos(m["sim"])[2]
        hero_pos = np.array([c["hero_xy"][0], c["hero_xy"][1], hz])
        R_h = 0.0017
        vis_mask = FX.clear_line_of_sight(c["crowd"].positions(rec["t"], 0.008), cam, hero_pos, R_h * 4.6)
        c["crowd"].update(rec["t"], 0.008, c["R_o"], lum=0.17, visible=vis_mask, fade=min(smooth(fx["tt"] / 0.5), 1.0 - smooth((fx["tt"] - fx_dur(fx, 4.4) + 0.5) / 0.5)))
        h = self.heroes["m1"]
        ring = min(smooth((fx["tt"] - 0.2) / 0.3), 1.0 - smooth((fx["tt"] - 1.6) / 0.5)) * 0.9
        h.update(hero_pos, R_h, tr.temp_at(m["sim"]), cam, t=rec["t"], ring=ring, halo=1.0, ring_lift=4.0)

    # --- fuel rod 1D --------------------------------------------------
    def k_fuel1d(self, rec, fx, cam):
        fm = self.rod_frame()
        f1 = json.load(open(os.path.join(self.A.ROOT, "out", "fuel1d.json"))) if "f1" not in self.cache else self.cache["f1"]
        self.cache["f1"] = f1
        g = f1["geometry_m"]
        cells = FX.fuel_cells(f1["profile_avg"], g["pellet_radius"], g["clad_inner_radius"], g["clad_outer_radius"])
        if self.fuel is None:
            self.fuel = HalfBlock(self.col, self.A)
        u = fx["u"]
        n = len(cells) * smooth((u - 0.10) / 0.62)
        tgt = np.array(rec["tgt"])
        P_ = 0.0125984
        top_local = np.array(fm.inverted() @ Vector(tgt))[2]
        self.fuel.update(fm, cells, g, n, top_local, 0.008, rec["t"], FX.wpp(tgt, cam, rec["lens"]), P_)

    # --- HP turbine ---------------------------------------------------
    def k_hp1d(self, rec, fx, cam):
        sec = json.load(open(os.path.join(self.A.ROOT, "out", "secondary1d.json"))) if "sec" not in self.cache else self.cache["sec"]
        self.cache["sec"] = sec
        stages = [s for s in sec["stages"] if s["turbine"] == "hp"]
        geom = self.A.BP.TUR.stage_geometry("hp")
        boxes = FX.StageBoxes.layout(geom, 73.0)
        if self.stages is None:
            self.stages = FX.StageBoxes()
            os.makedirs(os.path.join(self.A.ROOT, "out", "video"), exist_ok=True)
            json.dump(dict(boxes=[list(map(float, b)) for b in boxes], axis=[0.0, 12.5]), open(os.path.join(self.A.ROOT, "out", "video", "hp_stages.json"), "w"))
        ms = [m for m in rec["mols"] if m["id"] == "m2"]
        xh = self.TR["m2"].pos(ms[0]["sim"])[0] if ms else 73.0
        show = [smooth((xh - b[0] + 0.1) / 0.35) for b in boxes]
        wpx = FX.wpp(np.array(rec["tgt"]), cam, rec["lens"])
        self.stages.edges.mat.node_tree.nodes["Emission"].inputs["Strength"].default_value = 5.0
        # temperature palette stretched on 200 to 282 degC (strong contrast between stages)
        st2 = []
        for s in stages:
            s2 = dict(s)
            tm = 0.5 * (s["t_in_c"] + s["t_out_c"])
            tt = 15.0 + (min(max(tm, 200.0), 282.0) - 200.0) / 82.0 * 315.0
            s2["t_in_c"] = s2["t_out_c"] = tt
            st2.append(s2)
        self.stages.update(st2, boxes, (0.0, 12.5), cam, show, 4.6 * wpx, fill_alpha=0.22, mix_heat=0.0)
        if ms:
            self.draw_heroes(rec, cam, only=("m2",), scale_k=0.0108, cap=False)

    # --- relay scenes -------------------------------------------------
    def k_relay(self, rec, fx, cam):
        RelayScene.draw(self, rec, fx, cam)

    # --- CFD ----------------------------------------------------------
    def k_cfd(self, rec, fx, cam):
        from film_cfd import draw_cfd
        draw_cfd(self, rec, fx, cam)


Z_SUB = 0.012


def fx_dur(fx, default):
    return fx.get("dur", default)


class HalfBlock:
    """Half rod block (cut along its axis): pellet cells and cladding cells as vertical strips on the cut plane and half rings on the top."""

    def __init__(self, col, A):
        self.mat = FX.emission_attr_material("v2_halfblock", 1.15)
        self.ob = FX.new_object("v2_halfblock", col, self.mat)
        self.A = A

    def update(self, fm, cells, g, n_shown, top_local, height, t, wpx, P_, segs=64):
        cut_c = np.array([-0.5 * P_, -0.5 * P_, 0.0])
        tvec = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2)
        nvec = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)
        zt, zb = top_local, top_local - height
        gap = 3.2 * wpx
        Mw = lambda p: np.array(fm @ Vector(p))
        V, F, Cc = [], [], []
        off = 0

        def add(vl, fl, col):
            nonlocal off
            vv = np.array([Mw(p) for p in vl])
            V.append(vv)
            F.append(np.array(fl, np.int32) + off)
            ca = np.asarray(col, np.float32)
            Cc.append(np.c_[ca, np.ones(len(vv))] if ca.ndim == 2 else np.tile(np.r_[ca, 1.0], (len(vv), 1)))
            off += len(vv)

        th = np.linspace(0.0, 2 * math.pi, segs + 1)      # transverse cut: full concentric rings on the cut face
        n_full = int(math.floor(n_shown))
        flash = 0.0
        for i, (a, b, T, kind) in enumerate(cells):
            if i >= n_full + 1:
                break
            if i == n_full and n_shown - n_full <= 0.02:
                continue
            ra, rb = a + (gap * 0.5 if i else 0.0), b - gap * 0.5
            if rb <= ra + 1e-7:
                continue
            col = pellet_color(T) if kind == 0 else FX.lin(ZIRCALOY) * (0.75 + 0.25 * min(max((T - 339.0) / 40.0, 0.0), 1.0))
            top_col = col * (1.0 + 0.8 * (1.0 if i == n_full - 1 else 0.0) * (1.0 - smooth((n_shown - n_full) * 2)))
            # top half ring
            ring_v, ring_f = [], []
            for r in (ra, rb):
                for q in th:
                    ring_v.append(cut_c + r * (math.cos(q) * tvec + math.sin(q) * nvec) + np.array([0, 0, zt]))
            for j in range(segs):
                ring_f += [[j, j + 1, segs + 1 + j + 1], [j, segs + 1 + j + 1, segs + 1 + j]]
            add(ring_v, ring_f, top_col)
        # walls: cladding outer and inner, pellet outer (dark)
        for r, colw, flip in ((g["clad_outer_radius"], FX.lin(ZIRCALOY) * 0.55, False), (g["clad_inner_radius"], FX.lin(ZIRCALOY) * 0.12, True),
                              (g["pellet_radius"], np.array([0.03, 0.02, 0.02], np.float32), False)):
            if r != g["clad_outer_radius"] and n_shown < len(cells) * 0.70:      # the rod stub (outer cladding wall) is there from the first frame
                continue
            wv, wf = [], []
            for z in (zb, zt):
                for q in th:
                    wv.append(cut_c + r * (math.cos(q) * tvec + math.sin(q) * nvec) + np.array([0, 0, z]))
            for j in range(segs):
                a_, b_ = j, j + 1
                c_, d_ = segs + 1 + j, segs + 1 + j + 1
                wf += [[a_, d_, b_], [a_, c_, d_]] if not flip else [[a_, b_, d_], [a_, d_, c_]]
            if r == g["clad_outer_radius"]:                     # the stub is seen from both sides while it appears: no black hole through the back faces
                wf = wf + [[x[0], x[2], x[1]] for x in wf]
            if r == g["clad_outer_radius"]:                     # soft zircaloy metal look: Lambert shading plus a broad soft highlight along the stub
                Ld = np.array([-0.55, 0.65, 0.0]); Ld /= np.linalg.norm(Ld)
                nrm = np.array([math.cos(q) * tvec + math.sin(q) * nvec for q in th])
                lam = np.clip(nrm @ Ld, 0.0, 1.0)
                spec = np.clip(nrm @ Ld, 0.0, 1.0) ** 12
                shade = (0.45 + 0.75 * lam)[:, None] * colw[None, :] * 1.8 + 0.22 * spec[:, None]
                colw = np.concatenate([shade, shade], axis=0)
            add(wv, wf, colw)
        if n_shown < len(cells) * 0.98:                         # opaque cap of the stub under the growing rings
            cv = [cut_c + np.array([0, 0, zt - 0.00004])] + [cut_c + g["clad_outer_radius"] * (math.cos(q) * tvec + math.sin(q) * nvec) + np.array([0, 0, zt - 0.00004]) for q in th]
            cf = [[0, k + 1, k + 2] for k in range(segs)] + [[0, k + 2, k + 1] for k in range(segs)]
            add(cv, cf, FX.lin(ZIRCALOY) * 0.5)
        # the dark gap between pellet and cladding, on the cut face
        if n_shown >= len(cells) * 0.98:
            gv, gf = [], []
            for r in (g["pellet_radius"], g["clad_inner_radius"]):
                for q in th:
                    gv.append(cut_c + r * (math.cos(q) * tvec + math.sin(q) * nvec) + np.array([0, 0, zt + 0.00002]))
            for j in range(segs):
                gf += [[j, j + 1, segs + 1 + j + 1], [j, segs + 1 + j + 1, segs + 1 + j]]
            add(gv, gf, np.array([0.004, 0.004, 0.005], np.float32))
        if not V:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        FX.set_mesh(self.ob, np.concatenate(V), np.concatenate(F), {"col": (np.concatenate(Cc), "FLOAT_COLOR")}, smooth=False)
        for rc in (self.A.ST["recv_all"], self.A.ST["recv"]["nuclear"]):
            if self.ob.name not in rc.objects:
                rc.objects.link(self.ob)


class RelayScene:
    """Hand-built relay scenes: tubes cut lengthwise, primary or cooling water inside, secondary water or steam outside, the heat crossing the wall."""

    @staticmethod
    def build(F, which, rec, cam):
        A = F.A
        BLd = A.BP.NUC.BL
        r_o, wall = BLd.TUBE_OD / 2, BLd.TUBE_WALL
        r_i = r_o - 2.5 * wall          # wall drawn 2.5 times thicker than real so that the lit metal reads at this scale
        pitch = 1.4 * BLd.TUBE_OD
        if which == 1:
            base = np.array(A.BP.NUC.HANDOFF)
            az0 = math.radians(-62.0)
            c_dir = np.array([math.cos(az0), math.sin(az0), 0.0])
            ax = np.array([0, 0, 1.0])
        else:
            base = np.array(A.TRACKS["m2"].pos(A.TRACKS["m2"].events["handoff_2"]))
            el = math.radians(32.0)
            c_dir = np.array([math.cos(el), 0.0, math.sin(el)])
            ax = np.array([0, 1.0, 0])
        n_dir = -c_dir
        w_dir = np.cross(ax, n_dir) if which == 2 else np.cross([0, 0, 1.0], c_dir)
        col = F.col
        steel = bpy.data.materials.get("nuc_tube_hi") or bpy.data.materials.new("fx_steel")
        cutm = bpy.data.materials.get("cut") or bpy.data.materials.new("fx_cut")
        P = lambda w_, n_, z_: base + w_dir * w_ + n_dir * n_ + ax * z_
        obs = []
        ks = (-1, 0, 1, 2) if which == 1 else (-2, -1, 0, 1)
        L_t = 0.30
        dark = bpy.data.materials.get("v2_ghost_dark") or ghost_material("v2_ghost_dark", 0.35, 0.03, 0.30, "#4A5866")
        lit = bpy.data.materials.get("v2_wall_lit")
        if lit is None:
            lit = bpy.data.materials.new("v2_wall_lit")
            lit.use_nodes = True
            nt = lit.node_tree
            nt.nodes.clear()
            o_ = nt.nodes.new("ShaderNodeOutputMaterial")
            em_ = nt.nodes.new("ShaderNodeEmission")
            em_.inputs["Color"].default_value = (*FX.lin("#D6DEE8"), 1.0)
            em_.inputs["Strength"].default_value = 1.1
            nt.links.new(em_.outputs[0], o_.inputs["Surface"])
        for k in ks:
            if k == 0:                  # the one tube we look at: cut lengthwise, its metal wall lit
                (sv, sf), (cv, cf) = FX.half_tube(P(0.0, 0, 0), w_dir, n_dir, ax, r_i, r_o, L_t)
                o1 = FX.new_object(f"v2_tube_{which}_{k}", col, steel, shadow=True)
                FX.set_mesh(o1, sv, sf)
                o2 = FX.new_object(f"v2_tubecut_{which}_{k}", col, lit)
                FX.set_mesh(o2, cv, cf, smooth=False)
                obs += [o1, o2]
            else:                       # the neighbours: dark ghosts
                (sv, sf), _ = FX.half_tube(P(k * pitch, 0, 0), w_dir, n_dir, ax, r_i, r_o, L_t, back_only=False)
                o1 = FX.new_object(f"v2_tube_{which}_{k}", col, dark)
                FX.set_mesh(o1, sv, sf)
                obs.append(o1)
        for row, nn in ((1, pitch * 0.866), (2, pitch * 1.732)):
            for k in range(-4, 5):
                wk = (k + (0.5 if row % 2 else 0.0)) * pitch
                (sv, sf), _ = FX.half_tube(P(wk, nn, 0), w_dir, n_dir, ax, r_i, r_o, L_t, back_only=False)
                o = FX.new_object("v2_tube_back", col, dark)
                FX.set_mesh(o, sv, sf)
                obs.append(o)
        for ob in obs:
            for rc in (A.ST["recv_all"], A.ST["recv"]["nuclear"]):
                if ob.name not in rc.objects:
                    rc.objects.link(ob)
        lens = rec["lens"]
        frame_h = float(np.linalg.norm(cam - np.array(rec["tgt"]))) * 36.0 / lens
        R_h = 0.0112 * frame_h
        R_c = 0.8 * R_h
        # gap side of the heroes: relay 1 outside on +w, relay 2 outside on -w (steam side)
        gap_c = (pitch / 2) if which == 1 else -(pitch / 2)
        centers = np.array([k * pitch for k in ks])

        def acc_in(q):
            return (np.hypot(q[:, 0], q[:, 1]) < r_i - 1.6 * R_c) & (q[:, 1] > R_c * 1.2)

        def acc_out(q):
            ok = q[:, 1] > R_c * 1.2
            for c in centers:
                ok &= np.hypot(q[:, 0] - c, q[:, 1]) > r_o + 1.5 * R_c
            return ok
        n_in, n_out = (70, 120) if which == 1 else (90, 38)
        inside = FX.Crowd(f"in{which}", (-r_i, 0.0, -0.07), (r_i, r_i, 0.07), n_in, acc_in, flow=(0, 0, 1), seed=2, min_dist=R_c * 3.4)
        outside = FX.Crowd(f"out{which}", (min(centers) - pitch, 0.0, -0.07), (max(centers) + pitch, 0.016, 0.07), n_out, acc_out, flow=(0, 0, 1), seed=4,
                           min_dist=R_c * (3.6 if which == 1 else 5.0))
        for cr in (inside, outside):
            cr.P0 = np.array([P(*p) for p in cr.P0])
            ax_i = int(np.argmax(np.abs(ax)))
            cr.flow = ax.copy() if which == 2 else cr.flow
            cr.lo = np.zeros(3)
            cr.hi = np.zeros(3)
            cr.lo[ax_i], cr.hi[ax_i] = base[ax_i] - 0.07, base[ax_i] + 0.07
        hero_in = P(-0.0016 if which == 1 else 0.0016, R_h * 2.2, -0.004)
        hero_out = P(gap_c, R_h * 2.2, 0.004)
        rng = np.random.default_rng(6)

        def acc_b(q, r):
            loc = np.array([(q - base) @ w_dir, (q - base) @ n_dir])
            if loc[1] < r * 0.8 or loc[1] > 0.012:
                return False
            for c in centers:
                if np.hypot(loc[0] - c, loc[1]) < r_o + r * 0.9:
                    return False
            for hp in (hero_in, hero_out):
                if np.linalg.norm(q - hp) < R_h * 6.0:
                    return False
            return min(centers) - pitch < loc[0] < max(centers) + pitch
        nb, rmax = (26, 0.0011) if which == 1 else (9, 0.0016)
        bp, br = FX.boil_bubbles(rng, nb, np.array([min(centers) - pitch, 0.0, -0.06]), np.array([max(centers) + pitch, 0.012, 0.06]),
                                 lambda q, r: acc_b(base + w_dir * q[0] + n_dir * q[1] + ax * q[2], r), 0.0003, rmax)
        bubbles = FX.Layer(f"v2_bubbles_{which}", strength=3.0, col=col)
        wpx = FX.wpp(np.array(rec["tgt"]), cam, lens)
        parts = [FX.ring_mesh(P(*q), cam, r, max(r * 0.16, 1.4 * wpx), FX.lin("#F7F3EA"), alpha=0.9, segs=40) for q, r in zip(bp, br)]
        bubbles.fill(*FX.merge(parts))
        return dict(obs=obs, inside=inside, outside=outside, bubbles=bubbles, hero_in=hero_in, hero_out=hero_out, P=P, r_o=r_o, r_i=r_i, pitch=pitch,
                    R_h=R_h, base=base, w_dir=w_dir, n_dir=n_dir, ax=ax)

    @staticmethod
    def draw(F, fx_self, rec, fx, cam):
        pass


def _relay_draw(F, rec, fx, cam):
    which = fx["which"]
    key = ("relay", which)
    if key not in F.cache:
        F.cache[key] = RelayScene.build(F, which, rec, cam)
    c = F.cache[key]
    t = rec["t"]
    u = fx["u"]
    tt = fx["tt"]
    for ob in c["obs"]:
        ob.hide_render = False
    c["bubbles"].ob.hide_render = False
    fade = min(smooth(tt / 0.4), 1.0 - smooth((tt - 5.0) / 0.4))
    c["inside"].ob.hide_render = False
    c["outside"].ob.hide_render = False
    speed = 0.012 if which == 1 else 0.02
    c["inside"].update(t, speed, c["R_h"], lum=0.27, fade=fade, visible=FX.clear_line_of_sight(c["inside"].positions(t, speed), cam, c["hero_in"], c["R_h"] * 4.2))
    c["outside"].update(t, speed * 1.5, c["R_h"], lum=0.27, fade=fade, visible=FX.clear_line_of_sight(c["outside"].positions(t, speed * 1.5), cam, c["hero_out"], c["R_h"] * 4.2))
    TRK = F.TR
    src, dst = ("m1", "m2") if which == 1 else ("m3", "m2")
    # relay 1: the hero inside is m1 and the one outside appears (m2); relay 2: the hero outside is m2 (the droplet) and the one inside appears (m3)
    inside_name, outside_name = ("m1", "m2") if which == 1 else ("m3", "m2")
    born = {m["id"]: m for m in rec["mols"]}
    new_name = outside_name if which == 1 else inside_name
    b_new = born.get(new_name, {}).get("born", 0.0) if new_name in born else 0.0
    sim_in = born.get(inside_name, {}).get("sim", 0.0)
    ti = TRK[inside_name].temp_at(sim_in if inside_name in born else 0.0)
    to = TRK[outside_name].temp_at(born.get(outside_name, {}).get("sim", 0.0))
    R_h = c["R_h"]
    old_in_vis = 1.0 if which == 1 else min(smooth((u - 0.45) / 0.15), 1.0)
    h_in = F.heroes[inside_name]
    h_out = F.heroes[outside_name]
    cool = 1.0 - 0.7 * smooth((u - 0.5) / 0.4) if which == 1 else 1.0
    if which == 1:
        h_in.update(c["hero_in"], R_h, ti, cam, t=t, ring=0.0, halo=cool, ring_lift=4.0)
        h_out.update(c["hero_out"], R_h * max(b_new, 1e-3), to, cam, t=t + 0.7, ring=0.9 * b_new * (1 - smooth((tt - 4.6) / 0.6)), halo=b_new, ring_lift=4.0)
    else:
        h_out.update(c["hero_out"], R_h * (1.0 - 0.15 * smooth((u - 0.3) / 0.3)), to, cam, t=t + 0.7, ring=0.0, halo=cool * (1.0 - 0.6 * smooth((u - 0.5) / 0.4)), ring_lift=4.0)
        h_in.update(c["hero_in"], R_h * max(old_in_vis, 1e-3), ti, cam, t=t, ring=0.9 * old_in_vis * (1 - smooth((tt - 4.6) / 0.6)), halo=old_in_vis, ring_lift=4.0)


FilmFX.k_relay = lambda self, rec, fx, cam: _relay_draw(self, rec, fx, cam)
