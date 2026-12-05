"""Film v2: per-frame visual effects of plan.json (rec["fx"]) drawn on top of the plant scene by animate.py.

FilmFX.frame(rec) hides every effect object, applies the "world" the shot needs (which scene objects are hidden or ghosted) and draws the
effect of the shot: loops (wide shots), crowd + hero (follows), subchannel, fuel 1D block, HP stage boxes, relay scenes, CFD moments.
Everything is a pure function of the frame record (no state carried between frames except cached geometry), so any frame range can be
rendered by any Blender instance. Code and comments in English.
"""
import json
import math
import re
import os

import bpy
import numpy as np
from mathutils import Vector

import common as C
import flow as FL
import film_liquid as LQ
import fx as FX

HEAT = FX.lin(FX.HEAT)
FIELD_STOPS = ["#1E4E5C", "#2A9D8F", "#E9C46A", "#F4A261", "#F08A4B", "#FFF1D6"]       # field palette of the page cards (spec round 2)
ZIRCALOY = "#9AA4AF"                                                                    # silver-grey cladding
PELLET_RAMP = [(1253.0, "#FFF6D8"), (1030.0, "#FFD27A"), (800.0, "#F4A261"), (640.0, "#E0602A"), (538.0, "#8A2A12")]
VESSEL_PARTS = ("barrel", "cherenkov", "fuel", "fuel_nozzles", "guide_tubes", "head", "lower_core_plate", "lower_support",
                "outlet_insert", "upper_core_plate", "upper_support", "vessel")
FX_PREFIX_V3 = ("stages_", "v2_", "v3_", "plant_fx", "crowd_", "h2o_", "halo_", "ring_", "trail_", "loop_", "fx_", "molecule", "mol_outline", "pulse")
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

    def update(self, track, sim, sref, w_tau, R_h, dens, hero_pos, cam, ag, t, rad_fn, fade=1.0, lum=0.2, win=None):
        n = int(self.n_max * dens)
        self.last = None
        if n < 3 or fade <= 0.004:
            self.ob.hide_render = True
            return
        a, ph, pt = ag
        cr = FL.track_crowd(self.par, n, track, sim, sref, w_tau, rad_fn, R_h, cam, hero_pos, a, ph, t, win=win, straight=FL.sg_straight(track))
        P = cr["P"]
        R_c = cr["R_c"]
        keep = cr["ok"] & FL.clear_line(P, cam, hero_pos, R_h * 4.8) & (np.linalg.norm(P - hero_pos, axis=1) > R_h * 5.5)
        ii = np.nonzero(keep)[0]
        self.last = dict(idx=ii, tg=cr["tg"][ii], P=P[ii], C=cr["C"][ii], s=cr["s"][ii], rl=cr["rl"][ii], mol_r=cr["R_c"] * FL.H2O_EXT, jig=cr["jig"][ii], R_c=R_c, margin=cr["margin"])
        if len(ii) == 0:
            self.ob.hide_render = True
            return
        self.ob.hide_render = False
        par = self.par
        R = FX.rodrigues(par.axes[ii], par.ang0[ii] + par.spin[ii] * 0.9 * pt)
        V, F, Cc = FX.molecule_mesh(P[ii], R_c * par.size[ii] * fade, R, lum, subdiv=2, sides=8)
        FX.set_mesh(self.ob, V, F, {"col": (Cc, "FLOAT_COLOR")})


def tr_temp(F, m):
    return F.TR["m1"].temp_at(m["sim"])


class FilmFX:
    def __init__(self, A):
        self.A = A
        self.ST = A.ST
        self.TR = A.TRACKS
        self.col = FX.fx_collection()
        self.heroes = {n: FX.Hero(n) for n in ("m1", "m2", "m3")}
        self.crowd = FlowCrowd("track")
        self.crowd_sg = FlowCrowd("track_sg", n_max=1500)       # fix round: the crowd of the steam generator (separators, dryers) is twice as dense, the shell is wide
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

    def dark_steel(self):
        m = bpy.data.materials.get("v3_dark_steel")
        if m is None:
            m = bpy.data.materials.new("v3_dark_steel")
            m.use_nodes = True
            b = m.node_tree.nodes["Principled BSDF"]
            b.inputs["Base Color"].default_value = (0.045, 0.05, 0.058, 1.0)
            b.inputs["Metallic"].default_value = 0.5
            b.inputs["Roughness"].default_value = 0.6
        return m

    def flat_material(self, name, base, metallic, rough):
        m = bpy.data.materials.get(name)
        if m is None:
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            b = m.node_tree.nodes["Principled BSDF"]
            b.inputs["Base Color"].default_value = (*base, 1.0)
            b.inputs["Metallic"].default_value = metallic
            b.inputs["Roughness"].default_value = rough
            if "Specular IOR Level" in b.inputs and base[0] < 0.05:      # very dark matt surfaces: no sheen from the strong rig lights
                b.inputs["Specular IOR Level"].default_value = 0.0
        return m

    def restyle(self, ob, mat):
        self.swapped.append((ob, [m for m in ob.data.materials]))
        ob.data.materials.clear()
        ob.data.materials.append(mat)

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
                for nm in ("ground_platform", "site_apron", "ground_far", "operating_deck", "hall_floor", "turbine_pedestal", "condenser_plates", "steam_piping", "msr_shells", "msr_supports", "msr_nozzles",
                           "msr_chevron_plates", "msr_reheater_tubes", "heater_shells", "feedwater_piping", "feedwater_equipment", "cw_pipes", "condenser_hotwell_water", "heater_tubes_hp", "heater_tubes_lp"):
                    if D.get(nm) is not None:
                        self.hide(D[nm])
                for ob in D:      # the condenser sits below grade: no road, track or fence slab in front of it
                    if ob.type == "MESH" and ob.name.startswith("site_"):
                        self.hide(ob)
                for nm in ("tower_columns_kept", "tower_columns_removable", "tower_basin_concrete", "tower_shell_kept", "tower_shell_removable",
                           "tower_eliminators", "tower_fill_modules", "tower_fill_insert_neighbors", "tower_supports", "tower_nozzles"):
                    if D.get(nm) is not None:
                        self.ghostify(D[nm], weak=True)
                # the shell stays opaque steel, cut open (darker than the lit panel of the hall so that the tubes stand out)
                if D.get("condenser_waterboxes") is not None:   # the end plate seen through the bank: dark too
                    self.restyle(D["condenser_waterboxes"], self.flat_material("v3_cond_shell", (0.008, 0.010, 0.014), 0.0, 1.0))
                if D.get("condenser_shells") is not None:       # dark, matt interior: the red steam molecules and the labels stand out (R8, contrast)
                    self.restyle(D["condenser_shells"], self.flat_material("v3_cond_shell", (0.008, 0.010, 0.014), 0.0, 1.0))
                for nm in ("lp_outer_casing", "lp_outer_casing.001", "lp_outer_casing.002"):
                    if D.get(nm) is not None:
                        self.ghostify(D[nm], weak=True)
        elif mode == "contain":
            # R8: the loop 4 steam generator and its supports stand between the camera and the reactor vessel: they read as glass
            for ob in D:
                if ob.type == "MESH" and not ob.name.startswith(FX_PREFIX_V3) and (re.search(r"_loop\d$", ob.name) or ob.name.startswith(("pump_", "compartment", "surge", "crdm", "pressurizer", "supports")) or ob.name in ("deck", "crossover_leg", "cold_leg", "hot_leg")):
                    self.ghostify(ob, weak=True)
        elif mode == "fillz":
            for nm in ("tower_fill_modules", "tower_spray_cones", "tower_nozzles", "tower_mains_laterals", "tower_eliminators", "tower_rain", "tower_supports", "tower_risers"):
                if D.get(nm) is not None:
                    self.hide(D[nm])
            # the close-up draws its own flat sheet (FillScene): none of the real insert is shown
            for nm in ("tower_fill_insert_neighbors", "fill_insert_plates", "fill_insert_sheet_18", "fill_insert_sheet_19", "fill_insert_sheet_20",
                       "fill_insert_film", "fill_insert_drops"):
                if D.get(nm) is not None:
                    self.hide(D[nm])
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
        if LQ.STATE["range_set"]:                      # the liquid looks set their own volume depth range for the frame
            LQ.restore_volume_range()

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
        extra = (tuple(fx.get("ghost", ())), tuple(fx.get("hide", ())))      # R8: per shot occluders of the hero (ghosted or hidden)
        if (mode, extra) != self.mode:
            self.restore()
            self.apply_mode(mode)
            for nm in extra[0]:
                if bpy.data.objects.get(nm) is not None and bpy.data.objects[nm] not in [o for o, _ in self.swapped]:
                    self.ghostify(bpy.data.objects[nm])
            for nm in extra[1]:
                if bpy.data.objects.get(nm) is not None:
                    self.hide(bpy.data.objects[nm])
            self.mode = (mode, extra)
        self.begin()
        fn = getattr(self, "k_" + kind, None)
        if fn is not None:
            fn(rec, fx, cam)
        if fx.get("cond"):
            if getattr(self, "cond_scene", None) is None:
                from film_scenes import CondenserScene
                self.cond_scene = CondenserScene(self)
            self.cond_scene.frame(rec, fx, cam)
        sh = fx.get("shaft")
        if sh:
            if getattr(self, "shaft_cue", None) is None:
                from film_scenes import ShaftCue
                self.shaft_cue = ShaftCue(self.col)
            self.shaft_cue.draw(rec["rotor"], sh["spans"], sh["arrow"], cam, sh["a"], rec["lens"], n=sh.get("n", 3))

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
        out = rad[tr.segidx[i]].astype(float)
        # film v4: the radius changes smoothly across the boundary of two segments that both carry a crowd (no molecule jumps from the wide to the narrow zone)
        s = np.asarray(s, float)
        bounds = [float(tr.s_at(sg["t_enter_s"])) for sg in tr.segments]
        for j in range(1, len(names)):
            if rad[j - 1] > 0.0 and rad[j] > 0.0 and rad[j - 1] != rad[j]:
                lens_ = (bounds[j] - bounds[j - 1], (bounds[j + 1] if j + 1 < len(bounds) else float(tr.s[-1])) - bounds[j])
                hw = min(0.6, 0.4 * min(lens_))
                m = np.abs(s - bounds[j]) < hw
                if np.any(m):
                    u = np.clip((s[m] - bounds[j] + hw) / (2.0 * hw), 0.0, 1.0)
                    u = u * u * (3.0 - 2.0 * u)
                    out[m] = rad[j - 1] + (rad[j] - rad[j - 1]) * u
        return out

    def seg_radius(self, name, sim):
        tr = self.TR[name]
        return RAD[name].get(tr.segments[tr.seg_at(sim)]["name"], 0.0)

    def hero_jiggle(self, name, R, ag):
        """Offset (m) of the hero from its mean position: the jiggle of its agitation (smooth, band limited)."""
        a, ph, _pt = ag
        return FL.jiggle(self.hero_jph[name], ph, float(FL.agit_amp(a)) * 2.0 * R)[0]

    def draw_heroes(self, rec, cam, only=None, scale_k=0.0108, ring_t=None, cap=True, lift=0.0, R_world=None, ag=None, ring_const=0.0, shift=None):
        """Heroes. R_world (m) is the fixed world size of the molecule of the zone (R3); without it the hero is a beacon of fixed screen size
        (wide shots: the 'we are here' marker). ag = (a, jiggle phase, tumble phase) of the agitation (R5)."""
        fh = self.fh(rec)
        for m in rec["mols"]:
            if only and m["id"] not in only:
                continue
            tr = self.TR[m["id"]]
            sim = m["sim"]
            pos = np.array(tr.pos(sim))
            if shift is not None:
                pos = pos + shift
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
            self.loops.update(cam, rec["lens"], fx.get("active"), frac=fx.get("frac"), px={"primary": 11.0, "secondary": 26.0, "cooling": 26.0}, dim=0.5 * alpha, lift=0.012, alpha=alpha,
                              mix=fx.get("mix", 1.0))
        else:
            for l in self.loops.layers.values():
                l.hide()
        # the heroes are small beacons in the wide shots
        self.draw_heroes(rec, cam, scale_k=0.0042, cap=False)

    def pipe_cover(self, track, show):
        """Fix round 3: loop 1 of the main steam line is built as a HALF pipe (lib3d.half_pipe, cut by cut_frames: horizontal runs lose the top half, vertical runs the half
        facing the camera). Against the black sky only the lit lower half shows, and the molecules (0.2 m extent in a 0.32 m inner radius) read as riding on a white
        band. This draws the missing half as a ghost (fresnel rim, transparent inside) from the nozzle to the entry of the turbine hall, so that the whole pipe outline
        reads and the crowd sits between two walls."""
        ob = getattr(self, "pipe_cover_ob", None)
        if ob is None:
            ob = FX.new_object("fx_pipe_cover", self.col, self.ghost)
            seg = [sg for sg in track.segments if sg["name"] == "main_steam_line"][0]
            s_a, s_b = track.s_at(seg["t_enter_s"]), track.s_at(seg["t_exit_s"])
            ss = np.arange(s_a, s_b, 0.4)
            P = np.array([track.pos_at_s(x) for x in ss])
            T = np.array([track.pos_at_s(x + 0.05) - track.pos_at_s(max(x - 0.05, 0.0)) for x in ss])
            T /= np.linalg.norm(T, axis=1, keepdims=True)
            u = FL.cut_side(T)
            v = np.cross(T, u)
            r_o = 0.7112 / 2 + 0.04                                      # outer radius of loop 1 (data/plant.json main_steam.pipe_od + insulation)
            phis = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 17)
            V = np.concatenate([P + r_o * (u * math.cos(f) + v * math.sin(f)) for f in phis]).reshape(len(phis), len(ss), 3).transpose(1, 0, 2).reshape(-1, 3)
            nk = len(phis)
            tri = []
            for i in range(len(ss) - 1):
                for k in range(nk - 1):
                    a, b, c, d = i * nk + k, i * nk + k + 1, (i + 1) * nk + k + 1, (i + 1) * nk + k
                    tri += [[a, b, c], [a, c, d]]
            FX.set_mesh(ob, V, np.array(tri, np.int32))
            self.pipe_cover_ob = ob
        ob.hide_render = not show

    def k_crowd(self, rec, fx, cam):
        hero = fx["hero"]
        ms = [m for m in rec["mols"] if m["id"] == hero]
        if not ms:
            return
        m = ms[0]
        tr = self.TR[hero]
        sim = m["sim"]
        R = FL.ZONE_R[hero]["tower_fill"] if fx.get("fillfilm") else fx["R"]     # the fill close-up keeps its world size when it is the previous shot of a dissolve
        ag = fx["ag"]["hero"]
        if fx.get("fillfilm"):
            ag = FL.calm_ag(ag, FL.FILL_CALM_AMP, FL.FILL_CALM_FREQ)
        hero_pos = np.array(tr.pos(sim)) + self.hero_jiggle(hero, R, ag)
        shift = None
        if fx.get("cond"):
            p0 = np.array(tr.pos(sim))
            shift = FL.cond_lane(p0) - p0              # v4: the steam hero comes down the middle of the steam space
            hero_pos = hero_pos + shift
        if fx.get("fillfilm"):
            # the hero sits in the film layer in front of the corrugated sheet (never behind its crests)
            if getattr(self, "fill_scene", None) is None:
                from film_scenes import FillScene
                self.fill_scene = FillScene(self)
            p0 = np.array(tr.pos(sim))
            shift = self.fill_scene.hero_shift(fx, p0, R)
            hero_pos = hero_pos + shift
        ring_t = fx["tt"] if fx["u"] < 0.5 and fx["shot"] in ("prim_b1", "sec_b1", "cool_b1", "prim_b2") else None
        # a molecule at its true size is tiny in the wide views: a thin ring stays on it as a locator (never a line along its path)
        self.draw_heroes(rec, cam, only=(hero,), ring_t=ring_t, R_world=R, ag=ag, ring_const=0.85 if R < 0.006 * self.fh(rec) else 0.0, shift=shift)
        self.crowd.last = None
        if fx.get("cond"):
            if getattr(self, "cond_scene", None) is None:
                from film_scenes import CondenserScene
                self.cond_scene = CondenserScene(self)
            self.cond_scene.steam(rec, fx, cam, hero_pos, float(tr.pos(fx["sref"])[2]), ag, m["vis"])
        elif fx.get("fillfilm"):
            self.fill_scene.frame(rec, fx, cam, hero_pos, sim, ag, R, m["vis"])
        elif fx.get("dens", 1.0) > 0:
            cw = self.crowd_sg if fx.get("pipe") == "sg" else self.crowd
            (self.crowd if cw is self.crowd_sg else self.crowd_sg).ob.hide_render = True
            cw.update(tr, sim, fx["sref"], fx["wt"], R, fx.get("dens", 1.0), hero_pos, cam, ag, rec["t"], lambda ss_: self.rad_at_s(hero, ss_), fade=m["vis"], win=fx.get("win"))
            self.crowd.last = cw.last
        if fx.get("liquid") and fx.get("pipe") == "sg":
            self.sg_water(rec, fx, cam)
        if fx.get("pipe") in ("sg", "steam"):
            self.pipe_cover(tr, True)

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
            hero0 = np.array([hero_xy[0], hero_xy[1], float(self.TR["m1"].pos(fx.get("sim0", self.TR["m1"].events["fuel_insert"]))[2])])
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
            R_o = FL.SUB_R * FL.CROWD_SCALE
            hz_local = hero0[2] - O[2]
            hxy_local = np.array(fm.inverted() @ Vector(hero0))[:2]

            def accept(q):
                ok = (q[:, 0] + q[:, 1]) / math.sqrt(2) >= -P_ / math.sqrt(2) + 0.0011
                ok &= (q[:, 0] + q[:, 1]) / math.sqrt(2) <= -P_ / math.sqrt(2) + 0.030
                for rx, ry, rr in rods:
                    ok &= np.hypot(q[:, 0] - rx, q[:, 1] - ry) > rr + 0.0007
                ok &= np.linalg.norm(q - np.array([hxy_local[0], hxy_local[1], hz_local]), axis=1) > FL.SUB_R * 8.0
                return ok
            crowd = FX.Crowd("sub", (-0.026, -0.026, -0.090), (0.036, 0.036, 0.006), 520, accept, flow=(0, 0, 1), seed=3, min_dist=R_o * 3.6)
            d_rod = np.min(np.stack([np.hypot(crowd.P0[:, 0] - rx, crowd.P0[:, 1] - ry) - rr for rx, ry, rr in rods]), axis=0)
            near = np.exp(-np.maximum(d_rod, 0.0) / 0.0035)               # 1 at the cladding, 0.37 at 3.5 mm
            crowd.P0 = np.array([W_(p) for p in crowd.P0])
            crowd.lo, crowd.hi = np.array([0, 0, O[2] - 0.090]), np.array([0, 0, O[2] + 0.006])
            rng_ = np.random.default_rng(23)
            self.cache[key] = dict(obs=obs, crowd=crowd, tw=tw, hero_xy=hero_xy, R_o=R_o, near=near, hz0=hero0[2], rods=rods, hxy_local=hxy_local, hz_local=hz_local, W_=W_, eps=rng_.uniform(-FL.SPREAD, FL.SPREAD, crowd.n),
                                   jph=rng_.uniform(0, 2 * math.pi, (crowd.n, 3, 3)))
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
        R_h = FL.SUB_R
        a_h, ph_h, pt_h = fx["ag"]["hero"]
        if fx.get("liquid"):
            return self.sub_liquid(rec, fx, cam, c, m, hero_pos, hz)
        cr = c["crowd"]
        span = cr.hi[2] - cr.lo[2]
        P = cr.P0.copy()
        P[:, 2] = cr.lo[2] + (cr.P0[:, 2] - cr.lo[2] + (hz - c["hz0"]) * (1.0 + c["eps"])) % span          # the crowd flows with the hero (R1, same law, spread +-10 %)
        a_i = np.clip(a_h * (0.5 + 0.5 * c["near"]) + 0.35 * c["near"], 0.0, 1.0)                           # the water near the rods jiggles more (R5)
        P = P + FL.jiggle(c["jph"], ph_h, FL.agit_amp(a_i) * 2.0 * R_h)
        keep = FX.clear_line_of_sight(P, cam, hero_pos, R_h * 4.6)
        fade = min(smooth(fx["tt"] / 0.5), 1.0 - smooth((fx["tt"] - fx_dur(fx, 4.4) + 0.5) / 0.5))
        ii = np.nonzero(keep)[0]
        if len(ii) == 0 or fade <= 0.004:
            cr.ob.hide_render = True
        else:
            cr.ob.hide_render = False
            Rm = FX.rodrigues(cr.axes[ii], cr.ang0[ii] + cr.spin[ii] * 0.9 * pt_h * (1.0 + 2.0 * a_i[ii]) / (1.0 + 2.0 * a_h))
            V, F_, Cc = FX.molecule_mesh(P[ii], c["R_o"] * cr.size[ii] * fade, Rm, 0.4, subdiv=2, sides=8)
            FX.set_mesh(cr.ob, V, F_, {"col": (Cc, "FLOAT_COLOR")})
        h = self.heroes["m1"]
        ring = min(smooth((fx["tt"] - 0.2) / 0.3), 1.0 - smooth((fx["tt"] - 1.6) / 0.5)) * 0.9
        hp = hero_pos + self.hero_jiggle("m1", R_h, fx["ag"]["hero"])
        h.update(hp, R_h, tr.temp_at(m["sim"]), cam, t=pt_h, ring=ring, halo=1.0, ring_lift=4.0)

    def sub_liquid(self, rec, fx, cam, c, m, hero_pos, hz):
        """Film v4 (spec 7), core close-up between the rods: the water is a medium clipped by the cut plane of the insert (its front face IS the plane),
        the crowd is packed (molecules almost touching) in a thin slice just behind the cut face, every molecule flows with the hero."""
        P_ = 0.0125984
        R_h = FL.SUB_R
        R_o = c["R_o"]
        a_h, ph_h, pt_h = fx["ag"]["hero"]
        c["crowd"].ob.hide_render = True
        W_ = c["W_"]
        fm = self.rod_frame()
        O = np.array(fm.translation)
        u0 = -P_ / math.sqrt(2.0)                                   # the cut plane in the rod frame: u = (x + y) / sqrt 2
        key = "liq_sub"
        if key not in c:
            rng = np.random.default_rng(41)
            rods = c["rods"]
            hl = np.asarray(c["hxy_local"], float)

            def acc2(q):                                              # q = (u, v, z relative to the hero)
                xl = (q[:, 0] + q[:, 1]) / math.sqrt(2.0)
                yl = (q[:, 0] - q[:, 1]) / math.sqrt(2.0)
                ok = np.ones(len(q), bool)
                for rx, ry, rr in rods:
                    ok &= np.hypot(xl - rx, yl - ry) > rr + 0.0011
                ok &= np.linalg.norm(np.stack([xl - hl[0], yl - hl[1], q[:, 2]], axis=1), axis=1) > R_h * 9.0
                return ok
            lo = np.array([u0 + 0.0017, -0.075, -0.080])
            hi = np.array([u0 + 0.0036, 0.075, 0.080])
            pts = FL.packed_points(rng, (lo, hi), FL.LIQ_PACK * R_o, acc2, None, n_try=150000)
            par = FL.Particles(len(pts), 7)
            rng2 = np.random.default_rng(29)
            c[key] = dict(rel=pts, par=par, jph=rng2.uniform(0, 2 * math.pi, (len(pts), 3, 3)), n=len(pts),
                          ob=FX.new_object("crowd_sub_liq", self.col, FX.molecule_material("h2o_crowd_sub_liq", emit=0.55, rough=0.55)),
                          liq=LQ.Liquid(self.A, "core", sigma=60.0, emit=0.55, noise_scale=160.0, noise_amp=0.75, face_alpha=0.06, stretch=(1.0, 1.0, 0.25)))
            for ob in (c[key]["ob"], c[key]["liq"].vol, c[key]["liq"].face, c[key]["liq"].bub):
                for rc in (self.A.ST["recv_all"], self.A.ST["recv"]["nuclear"]):
                    if ob.name not in rc.objects:
                        rc.objects.link(ob)
        L = c[key]
        pts = L["rel"]
        loc = np.stack([(pts[:, 0] + pts[:, 1]) / math.sqrt(2.0), (pts[:, 0] - pts[:, 1]) / math.sqrt(2.0), pts[:, 2] + (hz - O[2])], axis=1)   # the liquid moves as one with the hero
        # position of the molecules in the world, with the jiggle of the heat (a molecule near a rod jiggles more)
        d_rod = np.min(np.stack([np.hypot(loc[:, 0] - rx, loc[:, 1] - ry) - rr for rx, ry, rr in c["rods"]]), axis=0)
        near = np.exp(-np.maximum(d_rod, 0.0) / 0.0035)
        a_i = np.clip(a_h * (0.5 + 0.5 * near) + 0.35 * near, 0.0, 1.0)
        P = np.array([W_(p) for p in loc]) + FL.jiggle(L["jph"], ph_h, FL.agit_amp(a_i) * 2.0 * R_h)
        keep = FX.clear_line_of_sight(P, cam, hero_pos, R_h * 7.5)
        fade = min(smooth(fx["tt"] / 0.5), 1.0 - smooth((fx["tt"] - fx_dur(fx, 4.4) + 0.5) / 0.5))
        ii = np.nonzero(keep)[0]
        par = L["par"]
        if len(ii) == 0 or fade <= 0.004:
            L["ob"].hide_render = True
        else:
            L["ob"].hide_render = False
            Rm = FX.rodrigues(par.axes[ii], par.ang0[ii] + par.spin[ii] * 0.9 * pt_h * (1.0 + 2.0 * a_i[ii]) / (1.0 + 2.0 * a_h))
            dh = np.linalg.norm(P[ii] - hero_pos, axis=1)
            dim = (0.50 + 0.50 * np.exp(-(dh / 0.020) ** 2))[:, None, None] * np.ones((1, 1, 3))              # the crowd far from the hero is dimmer: the hero reads first
            V, F_, Cc = FX.molecule_mesh(P[ii], R_o * par.size[ii] * fade, Rm, 0.24, subdiv=2, sides=8, tint=dim)
            FX.set_mesh(L["ob"], V, F_, {"col": (Cc, "FLOAT_COLOR")})
        # the medium: slab behind the cut plane, 3 cm deep
        eu, ev, ez = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0), np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0), np.array([0.0, 0.0, 1.0])
        org = W_((0.0, 0.0, 0.0))
        eu_w, ev_w, ez_w = [np.array(fm.to_3x3() @ Vector(tuple(a))) for a in (eu, ev, ez)]
        zr = hz - O[2]
        depth = 0.032
        Vv, Fv = LQ.box_mesh(org, eu_w, ev_w, ez_w, (u0 + 0.0002, u0 + depth), (-0.08, 0.08), (zr - 0.09, zr + 0.09))
        lq = L["liq"]
        lq.set_volume(Vv, Fv)
        Vf = np.array([org + eu_w * (u0 + 0.00012) + ev_w * a + ez_w * b for a, b in ((-0.08, zr - 0.09), (0.08, zr - 0.09), (0.08, zr + 0.09), (-0.08, zr + 0.09))])
        lq.set_face(Vf, np.array([[0, 1, 2], [0, 2, 3]], np.int32), np.full(4, fade))
        lq.drift(-ez_w * (hz - c["hz0"]))
        ctr = org + eu_w * (u0 + depth / 2)
        dist = float(np.linalg.norm(cam - ctr))
        LQ.set_volume_range(max(dist - 0.12, 0.02), dist + 0.12, samples=64)
        h = self.heroes["m1"]
        ring = min(smooth((fx["tt"] - 0.2) / 0.3), 1.0 - smooth((fx["tt"] - 1.6) / 0.5)) * 0.9
        hp = hero_pos + self.hero_jiggle("m1", R_h, fx["ag"]["hero"])
        h.update(hp, R_h * 1.25, tr_temp(self, m), cam, t=pt_h, ring=ring, halo=1.0, halo_scale=3.2, ring_lift=4.0, ring_scale=4.4, ring_w=0.26 * R_h)

    # --- Film v4: steam generator cutaway, the water of the shell cut by the same plane as the steel ---
    def sg_water(self, rec, fx, cam):
        from film_scenes import SGWater
        if getattr(self, "sg_w", None) is None:
            self.sg_w = SGWater(self)
        self.sg_w.frame(rec, fx, cam)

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


def _relay_draw(F, rec, fx, cam):
    """Hand-built tube close-ups (film_scenes.FlowScene): relay 1 (which 1), relay 2 (which 2), boiling (which 3)."""
    from film_scenes import FlowScene
    key = ("flow", fx["which"])
    if key not in F.cache:
        F.cache[key] = FlowScene(F, fx["which"])
    F.cache[key].frame(rec, fx, cam)


FilmFX.k_relay = lambda self, rec, fx, cam: _relay_draw(self, rec, fx, cam)
