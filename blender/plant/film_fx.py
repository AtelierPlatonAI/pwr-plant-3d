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
import fx as FX

HEAT = FX.lin(FX.HEAT)
FIELD_STOPS = ["#1E4E5C", "#2A9D8F", "#E9C46A", "#F4A261", "#F08A4B", "#FFF1D6"]       # field palette of the page cards (spec round 2)
ZIRCALOY = "#9AA4AF"                                                                    # silver-grey cladding
PELLET_RAMP = [(1253.0, "#FFF6D8"), (1030.0, "#FFD27A"), (800.0, "#F4A261"), (640.0, "#E0602A"), (538.0, "#8A2A12")]
VESSEL_PARTS = ("barrel", "cherenkov", "fuel", "fuel_nozzles", "guide_tubes", "head", "lower_core_plate", "lower_support",
                "outlet_insert", "upper_core_plate", "upper_support", "vessel")
TOWER_KEEP = ("tower_shell_kept", "tower_shell_removable")
# inner radius (m) of the flow volume per molecule segment: the crowd lives in the half of it facing away from the camera (cut-away)
RAD = {
    "m1": {"core": 0.0, "upper_plenum": 0.0, "outlet_nozzle": 0.37, "hot_leg": 0.37, "sg_inlet_plenum": 0.0, "sg_tubes": 0.0},
    "m2": {"sg_bundle": 1.3, "sg_separators": 1.2, "sg_dryers": 1.2, "sg_steam_outlet": 0.5, "main_steam_line": 0.38, "steam_valves": 0.38,
           "hp_turbine": 0.0, "crossunder": 0.7, "msr": 0.0, "crossover": 1.1, "lp_turbine": 0.0, "condenser_shell": 1.6},
    "m3": {"condenser_tube": 0.0, "cw_outlet_box": 1.0, "cw_return_pipe": 1.0, "tower_riser": 0.9, "tower_distribution": 0.7, "tower_spray": 0.0,
           "tower_fill": 0.0, "tower_air": 0.0, "plume": 0.0},
}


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


class TrackCrowd:
    """Crowd of dimmer molecules around the hero, flowing along the molecule track inside the local pipe (half-pipe facing away from the
    camera: the cut-away). Low-discrepancy sequences give an even spread, the positions are a function of time only."""

    def __init__(self, tag, n_max=260, seed=3):
        k = np.arange(1, n_max + 1)
        self.u0 = (k * 0.6180339887) % 1.0
        self.rho = (k * 0.7548776662) % 1.0
        self.phi = ((k * 0.5698402910) % 1.0 - 0.5) * math.pi
        self.rel = ((k * 0.3247179572) % 1.0 - 0.5) * 2.0
        rng = np.random.default_rng(seed)
        self.axes = FX.random_axes(rng, n_max)
        self.ang0 = rng.uniform(0, 2 * np.pi, n_max)
        self.spin = rng.uniform(0.4, 1.4, n_max)
        self.size = rng.uniform(0.9, 1.1, n_max)
        self.ob = FX.new_object(f"crowd_{tag}", FX.fx_collection(), FX.molecule_material(f"h2o_crowd_{tag}", emit=0.27, rough=0.55))
        self.n_max = n_max
        self.last = None

    def update(self, track, s_hero, hero_pos, length, r_pipe, dens, t, R_h, cam, vh, fade=1.0, fast=1.0, rad_fn=None):
        n = int(self.n_max * dens)
        if n < 3 or fade <= 0.004:
            self.ob.hide_render = True
            return
        idx = np.arange(n)
        W = length
        drift = self.rel[idx] * 0.28 * max(vh, 0.05) * fast / W
        s = s_hero + W * (((self.u0[idx] + drift * t) % 1.0) - 0.5)
        s = np.clip(s, 0.0, track.s[-1])
        P = np.stack([np.interp(s, track.s, track.xyz[:, k]) for k in range(3)], axis=1)
        d = 0.15
        Pa = np.stack([np.interp(np.clip(s + d, 0, track.s[-1]), track.s, track.xyz[:, k]) for k in range(3)], axis=1)
        Pb = np.stack([np.interp(np.clip(s - d, 0, track.s[-1]), track.s, track.xyz[:, k]) for k in range(3)], axis=1)
        tg = Pa - Pb
        tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        v = np.asarray(hero_pos, float) - np.asarray(cam, float)
        v /= np.linalg.norm(v)
        e1 = v[None, :] - (tg @ v)[:, None] * tg                       # view direction projected on the cross-section
        nrm = np.linalg.norm(e1, axis=1, keepdims=True)
        e1 = np.where(nrm > 1e-4, e1 / np.maximum(nrm, 1e-9), np.cross(tg, [0, 0, 1.0]))
        e2 = np.cross(tg, e1)
        # strictly inside the fluid volume of the segment the molecule is in: distance to the axis <= 0.8 x inner radius (molecule radius included)
        rl_s = rad_fn(s) if rad_fn is not None else np.full(n, r_pipe)
        mol_r = 0.8 * R_h * 1.1
        r_max = np.minimum(0.8 * rl_s, 0.93 * rl_s - mol_r)
        r = np.maximum(r_max, 0.0) * np.sqrt(self.rho[idx])
        off = r[:, None] * (np.cos(self.phi[idx])[:, None] * e1 + np.sin(self.phi[idx])[:, None] * e2)
        P = P + off
        keep = FX.clear_line_of_sight(P, cam, hero_pos, R_h * 4.8) & (np.linalg.norm(P - hero_pos, axis=1) > R_h * 5.5) & (r_max > 0.15)
        ii = np.nonzero(keep)[0]
        self.last = dict(P=P[ii], C=P[ii] - off[ii], s=s[ii], rl=rl_s[ii], mol_r=mol_r)       # kept for the automatic crowd check
        if len(ii) == 0:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        R = FX.rodrigues(self.axes[idx][ii], self.ang0[idx][ii] + self.spin[idx][ii] * t * 0.9)
        V, F, Cc = FX.molecule_mesh(P[ii], 0.8 * R_h * self.size[idx][ii] * fade, R, 0.2, subdiv=2, sides=8)
        FX.set_mesh(self.ob, V, F, {"col": (Cc, "FLOAT_COLOR")})


class FilmFX:
    def __init__(self, A):
        self.A = A
        self.ST = A.ST
        self.TR = A.TRACKS
        self.col = FX.fx_collection()
        self.heroes = {n: FX.Hero(n) for n in ("m1", "m2", "m3")}
        self.crowd = TrackCrowd("track")
        self.waves = FX.Layer("v2_waves", strength=3.2, col=self.col)
        self.waves_core = FX.Layer("v2_waves_core", strength=6.0, col=self.col)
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

    def hall_aids(self, rec, cam, hero, tr, s_h, fh):
        """Top views of the hall: a clean lit path of the circuit around the hero (smoothed track) and a local glass sleeve around the hero, so that it
        reads as inside the pipe. The sleeve is a magnified section of the pipe (the real pipe is far thinner than the hero at this scale)."""
        if getattr(self, "path_layer", None) is None:
            self.path_layer = FX.Layer("v2_track_path", strength=3.6, col=self.col)
            self.sleeve = FX.Layer("v2_glass_sleeve", strength=1.6, col=self.col)
        lens = rec["lens"]
        n = 260
        half = 2.4 * fh
        ss_ = np.clip(np.linspace(s_h - half, s_h + half, n), 0.0, tr.s[-1])
        Q = np.stack([np.interp(ss_, tr.s, tr.xyz[:, k]) for k in range(3)], axis=1)
        sig = max((0.16 if self.mode == "cond" else 0.07) * fh / (2 * half / n), 1.0)                      # smoothing in samples: rounds the small wiggles, keeps the real bends
        kx = np.arange(-int(3 * sig), int(3 * sig) + 1)
        ker = np.exp(-0.5 * (kx / sig) ** 2)
        ker /= ker.sum()
        pad = int(3 * sig)
        Qs = np.stack([np.convolve(np.pad(Q[:, k], pad, mode="edge"), ker, mode="valid") for k in range(3)], axis=1)
        d = np.linalg.norm(Qs - cam[None, :], axis=1)
        wpp = d * (FX.SENSOR_H / 2.0 / lens) / (FX.FRAME_H / 2.0)
        al = np.exp(-(((ss_ - s_h) / ((0.3 if self.mode == "cond" else 1.3) * fh)) ** 2))
        V, F, Cc, A = FX.tube_mesh(Qs, 0.5 * 7.0 * wpp, 8, color=FX.lin("#FFD38A"), alpha=al)
        self.path_layer.fill(V, F, Cc, A * 0.9)
        # glass sleeve around the hero: radius 2.6 hero radii, length +-9 radii, fade to 0 at both ends
        R_h = 0.015 * fh
        r_s = 2.3 * R_h
        m = 40
        s2 = np.clip(np.linspace(s_h - 9 * R_h, s_h + 9 * R_h, m), 0.0, tr.s[-1])
        P2 = np.stack([np.interp(s2, ss_, Qs[:, k]) for k in range(3)], axis=1)
        fade = np.sin(np.linspace(0.0, np.pi, m)) ** 1.5
        V2, F2, C2, A2 = FX.tube_mesh(P2, r_s, 20, color=FX.lin("#CFEAF7"), alpha=fade)
        self.sleeve.fill(V2, F2, C2, A2 * 0.11)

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

    def draw_heroes(self, rec, cam, only=None, scale_k=0.0108, ring_t=None, cap=True, lift=0.0):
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
            k = scale_k * (0.55 if m.get("lap") else 1.0)
            R = k * fh
            rl = self.seg_radius(m["id"], sim) if cap and not m.get("lap") else 0.0
            if rl > 0.0:
                R = min(R, 0.29 * rl)
            if lift > 0.0:            # a small shift toward the camera (in radii of the hero): stays inside the glass sleeve, visible above the pipe wall
                u_c = cam - pos
                pos = pos + u_c / max(np.linalg.norm(u_c), 1e-9) * lift * R
            halo_r = max(3.0 * R, 0.02 * fh)
            ring = 0.0
            ring_r, ring_w = 4.0 * R, None
            if ring_t is not None:
                tt = ring_t
                ring = min(smooth(tt / 0.3), 1.0 - smooth((tt - 1.4) / 0.5)) if 0 <= tt < 2.0 else 0.0
                ring_r = max(4.0 * R, 0.03 * fh)
                ring_w = max(0.12 * R, 0.0012 * fh)
            h = self.heroes[m["id"]]
            h.update(pos, R * min(1.0, vis * 1.5), tr.temp_at(sim), cam, t=rec["t"], ring=ring, halo=vis, halo_scale=halo_r / R,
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
        hero_pos = np.array(tr.pos(sim))
        fh = self.fh(rec)
        rl = self.seg_radius(hero, sim)
        R = 0.0108 * fh
        if rl > 0:
            R = min(R, 0.29 * rl)
        big = fx.get("world") in ("hall", "cond") or fh >= 100.0        # top views of the turbine hall: the hero is a beacon larger than the pipe, the circuit is drawn as a lit path
        self.draw_heroes(rec, cam, only=(hero,), ring_t=fx["tt"] if fx["u"] < 0.5 and fx["shot"] in ("prim_b1", "sec_b1", "cool_b1", "prim_b2") else None,
                         scale_k=0.015 if big else 0.0108, cap=not big, lift=0.9 if big else 0.0)
        if big:
            self.hall_aids(rec, cam, hero, tr, tr.s_at(sim), fh)
        self.crowd.last = None
        if rl >= 0.25 and fx.get("pipe") not in ("core", "fill", "plume") and fx.get("dens", 1.0) > 0 and not big:
            s_h = tr.s_at(sim)
            length = max(2.0 * fh, 1.0)
            self.crowd.update(tr, s_h, hero_pos, length, rl, fx.get("dens", 1.0), rec["t"], R, cam, fx.get("vh", 1.0), fade=m["vis"],
                              fast=3.0 if fx.get("dens", 1.0) < 0.6 else 1.0, rad_fn=lambda ss_: self.rad_at_s(hero, ss_))

    # --- waves --------------------------------------------------------
    def front_lines(self, point_fn, s_vals, z0, z1, alpha_fn, cam, lens, tgt, curve=0.0, px=12.0, n=18):
        """Long gently curved wavefronts across the frame: point_fn(s, z) -> world point. Returns the ribbon parts (soft body + bright core)."""
        wpx = FX.wpp(tgt, cam, lens)
        body, core = [], []
        zz = np.linspace(z0, z1, n)
        zc = 0.5 * (z0 + z1)
        for s in s_vals:
            a = alpha_fn(s)
            if a < 0.02:
                continue
            pts = np.array([point_fn(s + curve * (z - zc) ** 2, z) for z in zz])
            env = np.sin(np.linspace(0, np.pi, n)) ** 0.8
            body.append((pts, px * wpx, a * env))
            core.append((pts, 0.22 * px * wpx, a * env))
        return body, core

    def draw_fronts(self, body, core, cam):
        for layer, parts in ((self.waves, body), (self.waves_core, core)):
            if parts:
                layer.fill(*FX.ribbons([p[0] for p in parts], [p[1] for p in parts], [p[2] for p in parts], HEAT, cam, lift=0.0004))
            else:
                layer.hide()

    # --- rod frame ----------------------------------------------------
    def rod_frame(self):
        if "fm" not in self.cache:
            fm = bpy.data.objects["fuel_insert_frame"].matrix_world.copy()
            self.cache["fm"] = fm
        return self.cache["fm"]

    def cut_waves(self, rec, cam, t, intensity=1.0, z_span=0.075):
        fm = self.rod_frame()
        P_ = 0.0125984
        tgt = np.array(rec["tgt"])
        lens = rec["lens"]
        cut_c = np.array([-0.5 * P_, -0.5 * P_, 0.0])
        tvec = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2)
        fhh = self.fh(rec)
        lam = 0.12 * fhh
        sp = 0.10 * fhh
        z_loc = np.array(fm.inverted() @ Vector(tgt))[2]
        z0, z1 = z_loc - 0.58 * fhh, z_loc + 0.58 * fhh
        body, core = [], []
        for side in (1, -1):
            ph = (t * sp) % lam
            s_vals = [ph + j * lam for j in range(5)]

            def pf(s, z, side=side):
                return np.array(fm @ Vector(cut_c + tvec * side * s + np.array([0, 0, z])))

            def al(s):
                return intensity * smooth(s / (0.9 * lam)) * (1 - smooth((s - 3.4 * lam) / (1.4 * lam)))
            b, c_ = self.front_lines(pf, s_vals, z0, z1, al, cam, lens, tgt, curve=side * 0.36 / max(fhh, 1e-6), px=34.0)
            body += b
            core += c_
        self.draw_fronts(body, core, cam)

    def k_fuelctx(self, rec, fx, cam):
        self.cut_waves(rec, cam, rec["t"], 0.75)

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
        self.cut_waves(rec, cam, rec["t"], 0.7)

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
    # heat waves: fronts crossing the wall, from the hot side to the cold side, 3 to 4 at a time
    tgt = np.array(rec["tgt"])
    lens = rec["lens"]
    fhh = F.fh(rec)
    P = c["P"]
    r_o = c["r_o"]
    lam = 0.0034 * 1.9
    if which == 1:
        x_a, x_b = -0.0045, r_o + 0.0052
    else:
        x_a, x_b = -(r_o + 0.0052), 0.0045
    span = x_b - x_a
    env_t = smooth((u - 0.06) / 0.12) * (1 - smooth((u - 0.88) / 0.1))
    ph = (t * 0.0042) % lam
    s_vals = [x_a + ph + j * lam for j in range(5)]
    zoff = (tgt - c["base"]) @ c["ax"]

    def pf(s, z):
        return P(s, 0.0, z + zoff)

    def al(s):
        x = (s - x_a) / span
        return env_t * smooth(x / 0.18) * (1 - smooth((x - 0.72) / 0.28))
    body, core = [], []
    for j in range(5):                      # short curved arcs scattered along the tube, each crossing the wall
        zc = fhh * (((j * 0.382 + 0.17 * np.floor((t * 0.0042 + 0.0) / lam)) % 1.0) - 0.5) * 0.7
        b_, c_ = F.front_lines(pf, [s_vals[j]], zc - 0.15 * fhh, zc + 0.15 * fhh, al, cam, lens, tgt, curve=0.9 / max(fhh, 1e-6), px=30.0, n=14)
        body += b_
        core += c_
    F.draw_fronts(body, core, cam)


FilmFX.k_relay = lambda self, rec, fx, cam: _relay_draw(self, rec, fx, cam)
