"""Scene of the whole primary loop 1 (vessel, hot leg, steam generator, crossover leg, pump, cold leg).

Run:
  blender -b --factory-startup -P blender/build_loop.py -- --still overview --out out/stills/overview_raw.png [--preview]

Options: --still NAME (overview | sg_head | vessel), --out PATH, --preview (50 %, few samples),
         --no-render (build only, used by tests), --dump-params (rewrite blender/params.json),
         --samples N.
Every dimension comes from data/geometry.json (pwr/geom.py). Values added here live in blender/params.json.
"""
import json
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib3d import *  # noqa: E402,F401,F403
import lib3d as L3  # noqa: E402
from pwr.geom import G, P, PL  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


PREVIEW = "--preview" in ARGS
STILL = arg("--still", "overview")
OUT = os.path.abspath(arg("--out", os.path.join(L3.ROOT, "out", "stills", f"{STILL}_raw.png")))

Q = Params(os.path.join(L3.HERE, "params.json"))

PAL = {k: P(k) for k in ("background", "steel_dark", "steel_clad", "internals", "zircaloy", "spacer_grid",
                         "cut_face", "cherenkov")}
temp_color_lin = make_temp_color(P("temperature_stops"))
T_RANGE_C = P("temperature_range_c")  # temperature (degC) mapped to the ends of temperature_stops


def temp_norm(t_c):
    """Temperature in degC -> 0..1 position on the palette temperature stops."""
    return (t_c - T_RANGE_C[0]) / (T_RANGE_C[1] - T_RANGE_C[0])

# ---------------------------------------------------------------------------
# Constants from geometry.json
# ---------------------------------------------------------------------------
R_IN = G("vessel.inner_radius")
T_SHELL = G("vessel.shell_thickness")
R_OUT = R_IN + T_SHELL
ZC_BOT = G("vessel.bottom_head_center_z")
R_OUT_BOT = R_IN + G("vessel.bottom_head_thickness")
Z_MATE = G("vessel.flange_mating_z")
Z_HEAD_C = G("vessel.head_sphere_center_z")
R_FLANGE = G("vessel.flange_outer_radius")
R_BELT = G("vessel.nozzle_belt_outer_radius")
Z_BELT0, Z_BELT1 = G("vessel.nozzle_belt_z0"), G("vessel.nozzle_belt_z1")
R_NOZ_END = G("vessel.nozzle_end_radius")
A_IN, A_OUT = G("vessel.inlet_nozzle_azimuth"), G("vessel.outlet_nozzle_azimuth")
OTHER_OUT = [a for a in G("vessel.other_loops_outlet_azimuths") if abs(a - A_OUT) > 1e-6]
ID_OUT_NOZ, ID_IN_NOZ = G("vessel.outlet_nozzle_id"), G("vessel.inlet_nozzle_id")
R_BARREL_I, R_BARREL_O = G("internals.barrel_inner_radius"), G("internals.barrel_outer_radius")
CORE_Z0 = G("core.active_bottom_z")
CORE_Z1 = CORE_Z0 + G("core.active_height")
CORE_R = G("core.equivalent_radius")
T_COLD_C, T_HOT_C = G("thermal_hydraulics.t_cold"), G("thermal_hydraulics.t_hot")
T_COLD_N, T_HOT_N = temp_norm(T_COLD_C), temp_norm(T_HOT_C)


def core_exit_temperature_c():
    """Core exit temperature before the bypass mix (degC): out/loop1d.json if present, else t_hot."""
    path = os.path.join(L3.ROOT, "out", "loop1d.json")
    try:
        with open(path, encoding="utf-8") as fh:
            return next(sg["t_out_c"] for sg in json.load(fh)["segments"] if sg["name"] == "core")
    except (OSError, ValueError, KeyError, StopIteration):
        return T_HOT_C


T_CORE_OUT_N = temp_norm(core_exit_temperature_c())

SG_C = Vector((G("steam_generator.axis_x"), G("steam_generator.axis_y"), 0.0))
SG_R_HEAD_IN = G("steam_generator.channel_head_inner_radius")
SG_R_HEAD_OUT = SG_R_HEAD_IN + G("steam_generator.channel_head_thickness")
SG_Z_TS0 = G("steam_generator.tubesheet_bottom_z")
SG_Z_TS1 = SG_Z_TS0 + G("steam_generator.tubesheet_thickness")
SG_R_LOW = G("steam_generator.lower_shell_outer_radius")
SG_R_UP = G("steam_generator.upper_shell_outer_radius")
SG_Z_BUNDLE = SG_Z_TS1 + G("steam_generator.bundle_height_above_tubesheet")
SG_Z_CONE0, SG_Z_CONE1 = G("steam_generator.cone_z0"), G("steam_generator.cone_z1")
SG_Z_TOP = G("steam_generator.top_z")
SG_UBEND_MAX = G("steam_generator.ubend_radius_max")
SG_UBEND_MEAN = G("steam_generator.ubend_radius_mean")
SG_TUBE_LEN = G("steam_generator.mean_tube_length_above_tubesheet")
TUBE_OD = G("steam_generator.tube_od")
TUBE_WALL = G("steam_generator.tube_wall")
PLATE_AZ = G("steam_generator.divider_plate_azimuth_local")
SG_IN_AZ = G("steam_generator.inlet_nozzle_azimuth_local")
SG_OUT_AZ = G("steam_generator.outlet_nozzle_azimuth_local")
ELL = radial(PLATE_AZ)            # along the divider plate
NRM = Vector((-ELL.y, ELL.x, 0))  # across the divider plate (toward the inlet half)

PUMP_C = Vector((G("pump.axis_x"), G("pump.axis_y"), 0.0))
PUMP_Z_SUCTION = G("pump.suction_z")
PUMP_H = G("pump.overall_height")
PUMP_R_CASING = G("pump.casing_radius")
PUMP_ZC = G("pump.casing_center_z")

HOT = G("piping.hot_leg_points")
CROSS = G("piping.crossover_leg_points")
COLD = G("piping.cold_leg_points")
HOT_RI, HOT_RO = G("piping.hot_leg_id") / 2, G("piping.hot_leg_id") / 2 + G("piping.hot_leg_wall")
CROSS_RI, CROSS_RO = G("piping.crossover_leg_id") / 2, G("piping.crossover_leg_id") / 2 + G("piping.crossover_leg_wall")
COLD_RI, COLD_RO = G("piping.cold_leg_id") / 2, G("piping.cold_leg_id") / 2 + G("piping.cold_leg_wall")

# ---------------------------------------------------------------------------
# Estimates (written to blender/params.json)
# ---------------------------------------------------------------------------
CUT_AZ = (Q("cut.vessel_wedge_az0", -105.0, "cutaway design: sector removed on the vessel, contains both loop 1 nozzles"),
          Q("cut.vessel_wedge_az1", 25.0, "cutaway design"))
CUT_ZB = Q("cut.vessel_beam_bottom_z", -0.75, "cutaway design: the nozzle belt is kept between this z and z = 0 (nozzles cut by the plane z = 0)")
STEP = 0.05

STILLS = {
    "overview": dict(target=(6.2, -2.0, 8.4), az=Q("cam.overview_az", -82.0, "camera"), el=Q("cam.overview_el", 52.0, "camera"),
                     dist=Q("cam.overview_dist", 57.0, "camera"), lens=Q("cam.overview_lens", 85.0, "camera"),
                     face_az=-82.0, stream_r=0.032, light_scale=1.7, gain=1.4),
    "sg_head": dict(target=(10.5, -0.5, 3.0), az=Q("cam.sg_head_az", 198.0, "camera"), el=Q("cam.sg_head_el", 40.0, "camera"),
                    dist=Q("cam.sg_head_dist", 10.5, "camera"), lens=50.0, face_az=198.0, stream_r=0.018, light_scale=0.6, gain=1.8),
    "vessel": dict(target=(1.0, -0.4, -1.3), az=Q("cam.vessel_az", -52.0, "camera"), el=Q("cam.vessel_el", 28.0, "camera"),
                   dist=Q("cam.vessel_dist", 24.0, "camera"), lens=50.0, face_az=-52.0, stream_r=0.016, light_scale=0.9, gain=1.3,
                   vessel_only=True, stub_len=Q("cam.vessel_stub_length", 3.2, "length of the hot and cold leg stubs shown in the vessel still")),
}
CFG = dict(STILLS.get(STILL, STILLS["overview"]))
if arg("--cam"):  # debug override: tx,ty,tz,az,el,dist,lens
    _v = [float(x) for x in arg("--cam").split(",")]
    CFG.update(target=tuple(_v[:3]), az=_v[3], el=_v[4], dist=_v[5], lens=_v[6])


# Options set by blender/plant/nuclear.py before build_scene() (defaults reproduce the primary film scene).
OPTS = dict(
    streams=None,            # None: follow the --no-streams flag; False: no fake streamlines (the plant film uses real molecules)
    detailed_secondary=False,  # True: no simplified separators, deck and dryer (nuclear.py builds the real ones) + steam outlet nozzle neck
    front_row=False,         # True: tube lattice aligned on the loop 1 mean tube (front row), all tubes drawn
    hi_res_zone=None,        # (x, y, plan radius): tubes whose inlet leg is inside are built as smooth meshes in "u_tubes_hi"
)


def in_wedge(x, y, margin=0.0):
    if math.hypot(x, y) < 1e-6:
        return False
    return CUT_AZ[0] - margin <= angle_deg(x, y) <= CUT_AZ[1] + margin


def nozzle_frame(a_deg, z=0.0):
    ax = radial(a_deg)
    e1 = Z_AXIS.copy()
    e2 = ax.cross(e1)
    return dict(origin=Vector((0, 0, z)), ax=ax, e1=e1, e2=e2, phase=0.5)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_materials():
    mats = {k: principled(k, PAL[k if k != "cut" else "cut_face"], *v) for k, v in {
        "steel_dark": (1.0, 0.42), "steel_clad": (0.75, 0.34), "internals": (0.85, 0.34),
        "cut": (0.0, 0.62)}.items()}
    mats["zirc"] = fuel_material(PAL, CORE_Z0 - 0.05, CORE_Z1 + 0.05, CORE_Z0 + 0.05, 0.52, 0.085)
    mats["cherenkov"] = cherenkov_material(PAL, 0.32, CORE_Z0, CORE_Z1)
    mats["bundle"] = principled("bundle", "#090B0F", 0.0, 0.8)
    mats["bundle"].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0
    mats["tube"] = principled("tube", PAL["steel_clad"], 1.0, 0.28)
    mats["stream"] = stream_material()
    if "--debug-colors" in ARGS:
        for k, m in mats.items():
            if k in ("bundle", "tube"):
                m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 0, 0, 1) if k == "bundle" else (0, 1, 0, 1)
                m.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0
    return mats


# ---------------------------------------------------------------------------
# Vessel
# ---------------------------------------------------------------------------
def build_vessel(mats):
    m_out, m_cut, m_clad, m_int = mats["steel_dark"], mats["cut"], mats["steel_clad"], mats["internals"]
    cut_up = wedge_cut("cut_up", CUT_AZ[0], CUT_AZ[1], 0.0, 40.0)
    cut_dn = wedge_cut("cut_dn", CUT_AZ[0], CUT_AZ[1], -40.0, CUT_ZB)
    cuts = [cut_up, cut_dn]

    z_fl0 = Z_MATE - Q("vessel.flange_ring_height", 0.55, "vessel flange ring below the mating plane")
    prof = arc(ZC_BOT, R_OUT_BOT, -90, 0, 48) + [
        (R_OUT, ZC_BOT + 0.35), (R_OUT, Z_BELT0 - 0.25), (R_BELT, Z_BELT0), (R_BELT, Z_BELT1), (R_OUT, Z_BELT1 + 0.25),
        (R_OUT, z_fl0 - 0.2), (R_FLANGE, z_fl0), (R_FLANGE, Z_MATE), (R_IN, Z_MATE)] + arc(ZC_BOT, R_IN, 0, -90, 48)
    body = revolve("vessel", prof)

    # Nozzle forgings (loop 1 and the stubs of the 3 other loops), bored through the wall
    r_bore = {}
    noz_specs = [(A_IN, ID_IN_NOZ, COLD_RO), (A_OUT, ID_OUT_NOZ, HOT_RO)]
    for a_out in OTHER_OUT:
        noz_specs.append((a_out, ID_OUT_NOZ, HOT_RO))
        noz_specs.append((a_out + (A_IN - A_OUT), ID_IN_NOZ, COLD_RO))
    base_r = Q("vessel.nozzle_base_outer_radius", 0.62, "nozzle forging radius at the belt (belt height 1.33 m)")
    solids, bores = [], []
    for k, (a, idn, ro) in enumerate(noz_specs):
        rb = idn / 2
        prof_n = [(0, 2.0), (base_r, 2.0), (base_r, R_BELT + 0.02), (base_r - 0.10, R_BELT + 0.20), (ro, R_NOZ_END - 0.10),
                  (ro, R_NOZ_END), (0, R_NOZ_END)]
        solids.append(revolve(f"noz_{k}", prof_n, 128, **nozzle_frame(a)))
        bores.append(revolve(f"bore_{k}", [(0, 1.6), (rb, 1.6), (rb, R_NOZ_END + 0.3), (0, R_NOZ_END + 0.3)], 128, **nozzle_frame(a)))
        r_bore[a] = rb
    apply_bool(body, solids, "UNION")
    apply_bool(body, bores + cuts)

    def axis_dist(c, a):
        ax = radial(a)
        d = c.dot(ax)
        return (c - ax * d - Vector((0, 0, 0))).length if False else math.hypot(c.z, c.dot(tangential(a))), d

    def vessel_inner(c):
        for a, rb in r_bore.items():
            rr, d = axis_dist(c, a)
            if rr < rb + 0.01 and d > R_IN - 0.05:
                return True
        if c.z >= ZC_BOT:
            return math.hypot(c.x, c.y) < R_IN + 0.01 and c.z < Z_MATE - 0.01
        return (c - Vector((0, 0, ZC_BOT))).length < R_IN + 0.01

    def flush_end(c, nrm):
        for a in [s[0] for s in noz_specs]:
            if abs(c.dot(radial(a)) - R_NOZ_END) < 4e-3 and abs(nrm.dot(radial(a))) > 0.98:
                return True
        return False
    cut_end = Cut(None, flush_end) if False else None

    class FlushCut:
        test = staticmethod(flush_end)
    finish_mesh(body, [m_out, m_cut, m_clad], cuts + [FlushCut], vessel_inner, bevel=0.014)

    # Closure head (a gap of 8 mm with the vessel flange gives a visible parting line)
    z_h0 = Z_MATE + 0.008
    r_head_out = R_IN + G("vessel.closure_head_thickness")
    hprof = [(R_IN, z_h0), (R_FLANGE, z_h0), (R_FLANGE, Z_HEAD_C), (r_head_out, Z_HEAD_C)] \
        + arc(Z_HEAD_C, r_head_out, 0, 90, 48)[1:] + arc(Z_HEAD_C, R_IN, 90, 0, 48)
    head = revolve("head", hprof)
    apply_bool(head, cuts)

    def head_inner(c):
        if c.z > Z_HEAD_C - 0.01:
            return (c - Vector((0, 0, Z_HEAD_C))).length < R_IN + 0.01
        return math.hypot(c.x, c.y) < R_IN + 0.01
    finish_mesh(head, [m_out, m_cut, m_clad], cuts, head_inner, bevel=0.014)

    # Core barrel with its outlet opening and the outlet nozzle insert
    z_bf = G("internals.barrel_flange_z")
    bprof = [(R_BARREL_I, G("internals.barrel_bottom_z")), (R_BARREL_O, G("internals.barrel_bottom_z")),
             (R_BARREL_O, z_bf - 0.20), (R_IN - 0.012, z_bf - 0.20), (R_IN - 0.012, z_bf), (R_BARREL_I, z_bf)]
    barrel = revolve("barrel", bprof)
    rb_out = ID_OUT_NOZ / 2
    hole = revolve("barrel_hole", [(0, 1.5), (rb_out + 0.01, 1.5), (rb_out + 0.01, 2.1), (0, 2.1)], 96, **nozzle_frame(A_OUT))
    apply_bool(barrel, [hole] + cuts)
    finish_mesh(barrel, [m_int, m_cut], cuts, None, bevel=0.008)
    ins = revolve("outlet_insert", [(rb_out - 0.004, 1.90), (rb_out - 0.004, R_IN + 0.04), (rb_out + 0.09, R_IN + 0.04), (rb_out + 0.09, 1.90)],
                  96, **nozzle_frame(A_OUT))
    apply_bool(ins, cuts)
    finish_mesh(ins, [m_int, m_cut], cuts, None, bevel=0.006)

    # Plates
    for nm, z0, z1 in (("lower_support", G("internals.lower_support_plate_z0"), G("internals.lower_support_plate_z1")),
                       ("lower_core_plate", G("internals.lower_core_plate_z") - 0.04, G("internals.lower_core_plate_z") + 0.04),
                       ("upper_core_plate", G("internals.upper_core_plate_z0"), G("internals.upper_core_plate_z1")),
                       ("upper_support", G("internals.upper_support_plate_z0"), G("internals.upper_support_plate_z1"))):
        p = revolve(nm, [(0, z0), (R_BARREL_I + 0.02, z0), (R_BARREL_I + 0.02, z1), (0, z1)])
        apply_bool(p, cuts)
        finish_mesh(p, [m_int, m_cut], cuts, None, bevel=0.01)

    for o in solids + bores + [hole] + [c.obj for c in cuts]:
        bpy.data.objects.remove(o)
    return cuts


def build_core(mats, cuts):
    rows = G("core.assembly_rows")
    pitch = G("core.assembly_pitch")
    half = pitch / 2 - Q("core.assembly_gap", 0.0125, "water gap between assemblies") / 2
    z_nozzle_lo = G("internals.lower_core_plate_z") + 0.04
    z_top_noz = G("internals.upper_core_plate_z0") + 0.01
    bm_f, bm_n = bmesh.new(), bmesh.new()
    for jj, cnt in enumerate(rows):
        j = jj - len(rows) // 2
        for i in range(-(cnt // 2), cnt // 2 + 1):
            x, y = i * pitch, j * pitch
            if in_wedge(x, y):
                continue
            hz = (CORE_Z1 - CORE_Z0) / 2
            bmesh.ops.create_cube(bm_f, size=1.0, matrix=Matrix.Translation((x, y, CORE_Z0 + hz))
                                  @ Matrix.Diagonal((2 * half, 2 * half, 2 * hz, 1)))
            for z0, z1, hh in ((CORE_Z1 - 0.01, z_top_noz, 0.097), (z_nozzle_lo, CORE_Z0 + 0.01, 0.1)):
                bmesh.ops.create_cube(bm_n, size=1.0, matrix=Matrix.Translation((x, y, (z0 + z1) / 2))
                                      @ Matrix.Diagonal((2 * hh, 2 * hh, z1 - z0, 1)))
    f = obj_from_bm("fuel", bm_f)
    f.data.materials.append(mats["zirc"])
    b = f.modifiers.new("bevel", "BEVEL"); b.width = 0.006; b.segments = 2
    n = obj_from_bm("fuel_nozzles", bm_n)
    n.data.materials.append(mats["internals"])
    b = n.modifiers.new("bevel", "BEVEL"); b.width = 0.006; b.segments = 2

    # Guide tubes in the upper plenum
    z_g0, z_g1 = G("internals.upper_core_plate_z1"), G("internals.upper_support_plate_z0")
    gt_r = G("internals.guide_tube_radius")
    bm = bmesh.new()
    for i in range(-3, 4):
        for j in range(-3, 4):
            x, y = i * 0.43, j * 0.43
            if math.hypot(x, y) > 1.45 or in_wedge(x, y, 6):
                continue
            revolve_bm(bm, [(0, z_g0), (gt_r, z_g0), (gt_r, z_g1), (0, z_g1)], 32, origin=Vector((x, y, 0)))
    g = obj_from_bm("guide_tubes", bm)
    g.data.materials.append(mats["internals"])
    smooth_sharp(g)

    # Control rod drive housings on the head and flange nuts
    r_head_out = R_IN + G("vessel.closure_head_thickness")
    crdm_top = Z_HEAD_C + r_head_out + Q("vessel.crdm_housing_height", 1.15, "CRDM housing stub above the head dome (overall height 13.36 m in the table is probably with adapters)")
    bm = bmesh.new()
    for i in range(-3, 4):
        for j in range(-3, 4):
            x, y = i * 0.43, j * 0.43
            r = math.hypot(x, y)
            if r > 1.5 or in_wedge(x, y, 4):
                continue
            zs = Z_HEAD_C + math.sqrt(r_head_out ** 2 - r ** 2) - 0.15
            revolve_bm(bm, [(0, zs), (0.052, zs), (0.052, crdm_top), (0.072, crdm_top), (0.072, crdm_top + 0.16), (0, crdm_top + 0.16)],
                       32, origin=Vector((x, y, 0)))
    for k in range(48):
        a = -180 + 360 * (k + 0.5) / 48
        if in_wedge(math.cos(math.radians(a)), math.sin(math.radians(a)), 2):
            continue
        p = cyl(R_FLANGE - 0.12, a, 0)
        revolve_bm(bm, [(0, Z_HEAD_C), (0.085, Z_HEAD_C), (0.085, Z_HEAD_C + 0.2), (0, Z_HEAD_C + 0.2)], 24, origin=p)
    c = obj_from_bm("crdm_nuts", bm)
    c.data.materials.append(mats["internals"])
    smooth_sharp(c)

    # Cherenkov glow volume (full cylinder, visible in the open sector)
    v = revolve("cherenkov", [(0, CORE_Z0), (CORE_R, CORE_Z0), (CORE_R, CORE_Z1), (0, CORE_Z1)], 128)
    v.data.materials.append(mats["cherenkov"])


# ---------------------------------------------------------------------------
# Pipes
# ---------------------------------------------------------------------------
class Pipe:
    def __init__(self, name, points, bend_r, r_in, r_out, face_h):
        self.name = name
        self.pts, self.tang = fillet_polyline(points, bend_r, STEP)
        self.u = cut_frames(self.tang, face_h)
        self.r_in, self.r_out = r_in, r_out

    def truncate(self, keep_first=None, keep_last=None):
        """Keep only the first or last `keep_*` meters (the cut end is flush)."""
        n = int(round((keep_first or keep_last) / STEP)) + 1
        sl = slice(0, n) if keep_first else slice(len(self.pts) - n, len(self.pts))
        self.pts, self.tang, self.u = self.pts[sl], self.tang[sl], self.u[sl]

    def frame(self, i):
        t, u = self.tang[i], self.u[i]
        return self.pts[i], t, u, t.cross(u)

    def offset_point(self, i, a, b):
        p, t, u, v = self.frame(i)
        return p + u * a + v * b

    def offset_path(self, a, b):
        return [self.offset_point(i, a, b) for i in range(len(self.pts))]

    def build(self, mats):
        ob = half_pipe(self.name, self.pts, self.tang, self.u, self.r_in, self.r_out, caps="--no-caps" not in ARGS)
        for m in (mats["steel_dark"], mats["cut"], mats["steel_clad"]):
            ob.data.materials.append(m)
        smooth_sharp(ob)
        b = ob.modifiers.new("bevel", "BEVEL")
        b.width = 0.011
        b.segments = 3
        b.limit_method = "ANGLE"
        b.angle_limit = math.radians(35)
        b.use_clamp_overlap = True
        return ob


# ---------------------------------------------------------------------------
# Steam generator
# ---------------------------------------------------------------------------
def sg_frame():
    return dict(origin=SG_C)


def build_sg(mats):
    m_out, m_cut, m_clad, m_int = mats["steel_dark"], mats["cut"], mats["steel_clad"], mats["internals"]
    wall_low = Q("sg.lower_shell_wall", 0.095, "lower shell wall thickness")
    wall_up = Q("sg.upper_shell_wall", 0.10, "upper shell wall thickness")
    r_low_in, r_up_in = SG_R_LOW - wall_low, SG_R_UP - wall_up
    z_c = SG_Z_BUNDLE - SG_UBEND_MAX
    cz = SG_Z_TS0

    # Cutters: the body (above the tubesheet bottom) loses the half m < 0 (plane through the axis, parallel to the U-tube planes);
    # the channel head loses the two half spaces containing the nozzle axes (both nozzles are cut lengthwise).
    body_cut = halfspace_cut("sg_cut", SG_C, -ELL, SG_Z_TS0 - 0.07, 40.0)
    # nozzle directions (from the nozzle toward the head center), from the pipe end points
    e_in = Vector(HOT[-1])
    e_out = Vector(CROSS[0])
    c_head = Vector((SG_C.x, SG_C.y, SG_Z_TS0))
    a_in = (c_head - e_in).normalized()
    a_out = (c_head - e_out).normalized()
    n_in = Vector((-a_in.z, 0, a_in.x))
    n_out = Vector((0, -a_out.z, a_out.y))
    if n_in.z < 0:
        n_in = -n_in
    if n_out.z < 0:
        n_out = -n_out
    head_cut_in = tilted_halfspace_cut("head_cut_in", c_head, n_in)
    head_cut_out = tilted_halfspace_cut("head_cut_out", c_head, n_out)
    head_cuts = [head_cut_in, head_cut_out]
    body_cuts = [body_cut]

    # Channel head (hemisphere) with the two nozzle bores
    hprof = arc(cz, SG_R_HEAD_OUT, -90, 0, 64) + arc(cz, SG_R_HEAD_IN, 0, -90, 64)
    head = revolve("sg_head", hprof, 192, **sg_frame())
    bores = []
    for e, a, ri in ((e_in, a_in, HOT_RI), (e_out, a_out, CROSS_RI)):
        # bore from outside the head toward its center
        start = e - a * 0.6
        bores.append(revolve("sg_bore", [(0, 0.0), (ri, 0.0), (ri, 1.6), (0, 1.6)], 96, **axis_frame(start, a)))
    # nozzle necks (forgings) fused to the head
    necks = []
    for e, a, ri, ro in ((e_in, a_in, HOT_RI, HOT_RO), (e_out, a_out, CROSS_RI, CROSS_RO)):
        neck_r = ro + Q("sg.nozzle_neck_extra", 0.12, "SG nozzle forging thicker than the pipe")
        necks.append(revolve("sg_neck", [(0, 0.0), (neck_r, 0.0), (neck_r, 0.17), (0, 0.17)], 96,
                             **axis_frame(e, a)))
    if "--no-necks" not in ARGS:
        apply_bool(head, necks, "UNION")
    apply_bool(head, bores + head_cuts)

    def head_inner(c):
        d = (c - c_head).length
        if d < SG_R_HEAD_IN + 0.01:
            return True
        for e, a, ri in ((e_in, a_in, HOT_RI), (e_out, a_out, CROSS_RI)):
            v = c - e
            along = v.dot(a)
            if (v - a * along).length < ri + 0.01 and d < SG_R_HEAD_OUT + 0.4:
                return True
        return False
    finish_mesh(head, [m_out, m_cut, m_clad], head_cuts, head_inner, bevel=0.012)

    # Divider plate
    pl_r = SG_R_HEAD_IN + 0.04
    prof2 = [(math.cos(math.radians(a)) * pl_r, cz + math.sin(math.radians(a)) * pl_r) for a in range(180, 361, 6)]
    prof2 += [(pl_r, cz + 0.2), (-pl_r, cz + 0.2)]
    bm = bmesh.new()
    th = Q("sg.divider_plate_thickness", 0.07, "divider plate thickness") / 2
    front = [bm.verts.new(SG_C + ELL * x + NRM * -th + Vector((0, 0, z))) for x, z in prof2]
    back = [bm.verts.new(SG_C + ELL * x + NRM * th + Vector((0, 0, z))) for x, z in prof2]
    bm.faces.new(front)
    bm.faces.new(list(reversed(back)))
    for i in range(len(front)):
        j = (i + 1) % len(front)
        bm.faces.new((front[i], back[i], back[j], front[j]))
    plate = obj_from_bm("divider_plate", bm)
    apply_bool(plate, head_cuts)
    finish_mesh(plate, [m_int, m_cut], head_cuts, None, bevel=0.006, sharp_deg=30)

    # Tubesheet
    ts = revolve("tubesheet", [(0, SG_Z_TS0), (SG_R_HEAD_OUT, SG_Z_TS0), (SG_R_HEAD_OUT, SG_Z_TS1), (0, SG_Z_TS1)], 192, **sg_frame())
    apply_bool(ts, body_cuts)
    finish_mesh(ts, [m_out, m_cut], body_cuts, None, bevel=0.012)

    # Lower shell, cone, upper shell, top head (one closed profile of the half section: outer then inner)
    z_cyl = SG_Z_TOP - SG_R_UP
    detailed = OPTS["detailed_secondary"]
    z_fw = PL("sg_secondary.feedring_z")
    r_fw = PL("sg_secondary.feedwater_nozzle_id") / 2
    if detailed:  # steam outlet: neck forged on the top head, bored through (cut lengthwise by the plane through the axis)
        r_noz_i = PL("sg_secondary.steam_outlet_nozzle_id") / 2
        r_neck = r_noz_i + Q("sg.steam_nozzle_wall", 0.16, "steam outlet nozzle neck wall thickness")
        neck_h = Q("sg.steam_nozzle_height", 0.55, "steam outlet nozzle neck height above the top head")
        a_o = math.degrees(math.asin(r_neck / SG_R_UP))
        a_i = math.degrees(math.asin(r_noz_i / r_up_in))
        outer = [(SG_R_LOW, SG_Z_TS1), (SG_R_LOW, SG_Z_CONE0), (SG_R_UP, SG_Z_CONE1), (SG_R_UP, z_cyl)] \
            + arc(z_cyl, SG_R_UP, 0, 90 - a_o, 48)[1:] + [(r_neck, SG_Z_TOP + neck_h), (r_noz_i, SG_Z_TOP + neck_h)]
        inner = arc(z_cyl, r_up_in, 90 - a_i, 0, 48)[:-1] + [(r_up_in, SG_Z_CONE1), (r_low_in, SG_Z_CONE0), (r_low_in, SG_Z_TS1)]
    else:
        outer = [(SG_R_LOW, SG_Z_TS1), (SG_R_LOW, SG_Z_CONE0), (SG_R_UP, SG_Z_CONE1), (SG_R_UP, z_cyl)] \
            + arc(z_cyl, SG_R_UP, 0, 90, 48)[1:]
        inner = arc(z_cyl, r_up_in, 90, 0, 48)[:-1] + [(r_up_in, SG_Z_CONE1), (r_low_in, SG_Z_CONE0), (r_low_in, SG_Z_TS1)]
    shell = revolve("sg_shell", outer + inner, 192, **sg_frame())
    if detailed:  # feedwater nozzle: forged boss on the upper shell, bored through (axis along NRM, so the half cut keeps it lengthwise)
        z_fw = PL("sg_secondary.feedring_z")
        r_fw = PL("sg_secondary.feedwater_nozzle_id") / 2
        fw_o = Vector((SG_C.x, SG_C.y, z_fw))
        boss = revolve("fw_boss", [(0, 0), (r_fw + 0.13, 0), (r_fw + 0.13, 1.3), (0, 1.3)], 96, **axis_frame(fw_o + NRM * (SG_R_UP - 0.4), NRM))
        bore = revolve("fw_bore", [(0, 0), (r_fw, 0), (r_fw, 3.0), (0, 3.0)], 96, **axis_frame(fw_o + NRM * 1.2, NRM))
        apply_bool(shell, [boss], "UNION")
        apply_bool(shell, [bore])
        for o in (boss, bore):
            bpy.data.objects.remove(o)
    apply_bool(shell, body_cuts)

    def shell_inner(c):
        r = math.hypot(c.x - SG_C.x, c.y - SG_C.y)
        if detailed and r < r_noz_i + 0.01 and c.z > z_cyl + 0.9 * SG_R_UP:
            return True
        if detailed:
            rel = c - Vector((SG_C.x, SG_C.y, z_fw))
            along = rel.dot(NRM)
            if along > 1.3 and math.hypot(rel.dot(ELL), rel.z) < r_fw + 0.012:
                return True
        if c.z > z_cyl:
            return (c - Vector((SG_C.x, SG_C.y, z_cyl))).length < r_up_in + 0.02
        if c.z > SG_Z_CONE1:
            return r < r_up_in + 0.02
        if c.z > SG_Z_CONE0:
            return r < (r_low_in + (r_up_in - r_low_in) * (c.z - SG_Z_CONE0) / (SG_Z_CONE1 - SG_Z_CONE0)) + 0.02
        return r < r_low_in + 0.02
    if detailed:  # darker inside so the internals read against it
        m_clad = principled("sg_inner", "#3C434B", 0.55, 0.5)
    finish_mesh(shell, [m_out, m_cut, m_clad], body_cuts, shell_inner, bevel=0.012)

    # Tube bundle: dark wrapper volume, with a trench in front of a few rows of real U-tubes
    pitch = Q("sg.tube_pitch", 1.4 * TUBE_OD, "tube pitch, about 1.4 OD (task spec)")
    row_dm = pitch * 0.866
    n_rows = int(Q("sg.shown_rows", 4, "number of U-tube rows drawn, parallel to the cut plane"))
    m0 = Q("sg.first_row_offset", 0.024, "distance of the first drawn row behind the cut plane")
    m_mean = m0 + 1.5 * row_dm  # lane coordinate of the loop 1 mean tube (frozen in data/primary/loop_paths.json)
    if OPTS["front_row"]:  # the mean tube is the front row, so the camera sees it entirely
        m0 = m_mean
    m_trench = m0 + (n_rows - 1) * row_dm + 0.03
    r_wrap = Q("sg.bundle_radius", 1.52, "tube bundle radius (wrapper)")
    wrap_low = revolve("wrapper_low", [(0, SG_Z_TS1), (r_wrap, SG_Z_TS1), (r_wrap, z_c), (0, z_c)], 160, **sg_frame())
    a_max = SG_UBEND_MAX
    # dome above z_c: vertical cylinder intersected with a horizontal cylinder along the plate (U-bends are semicircles)
    wrap_top = revolve("wrapper_top", [(0, z_c - 0.001), (r_wrap, z_c - 0.001), (r_wrap, z_c + a_max + 0.02), (0, z_c + a_max + 0.02)], 160, **sg_frame())
    hcyl = revolve("wrapper_hcyl", [(0, -3.0), (a_max + 0.02, -3.0), (a_max + 0.02, 3.0), (0, 3.0)], 128,
                   **axis_frame(Vector((SG_C.x, SG_C.y, z_c)), ELL))
    apply_bool(wrap_top, [hcyl], "INTERSECT")
    trench = halfspace_cut("trench", SG_C + ELL * m_trench, -ELL, SG_Z_TS1 - 0.01, 40.0)
    apply_bool(wrap_low, [trench])
    apply_bool(wrap_top, [trench])
    for w in (wrap_low, wrap_top):
        w.data.materials.clear()
        w.data.materials.append(mats["bundle"])
        smooth_sharp(w)

    if not detailed:
        # Steam separators and dryer (simplified), only where they are not cut
        bm = bmesh.new()
        deck_z = Q("sg.separator_deck_z", 15.6, "primary separator deck height")
        sep_r = Q("sg.separator_radius", 0.17, "swirl vane separator barrel radius")
        ring_pitch = 2.0 * sep_r + 0.12
        count = 0
        for ring, n in ((0, 1), (1, 6), (2, 12), (3, 18)):
            for k in range(n):
                ang = 2 * math.pi * k / max(n, 1) + 0.3 * ring
                p = SG_C + Vector((math.cos(ang), math.sin(ang), 0)) * (ring * ring_pitch)
                if (p - SG_C).dot(ELL) < 0.05:
                    continue
                revolve_bm(bm, [(0, deck_z), (sep_r, deck_z), (sep_r, deck_z + 1.7), (sep_r + 0.07, deck_z + 1.7),
                                (sep_r + 0.07, deck_z + 1.86), (0, deck_z + 1.86)], 40, origin=Vector((p.x, p.y, 0)))
                count += 1
        seps = obj_from_bm("separators", bm)
        seps.data.materials.append(m_int)
        smooth_sharp(seps)
        deck = revolve("deck", [(0, deck_z - 0.1), (r_up_in + 0.02, deck_z - 0.1), (r_up_in + 0.02, deck_z), (0, deck_z)], 160, **sg_frame())
        apply_bool(deck, body_cuts)
        finish_mesh(deck, [m_int, m_cut], body_cuts, None, bevel=0.01)
        dz0 = Q("sg.dryer_z", 18.15, "dryer bank bottom")
        bm = bmesh.new()
        for k in range(-9, 10):
            off = NRM * (k * 0.22)
            if abs(k * 0.22) > r_up_in - 0.1:
                continue
            half_len = math.sqrt(max(r_up_in ** 2 - (k * 0.22) ** 2, 0.01)) - 0.05
            c0 = SG_C + off
            verts = [c0 + ELL * (-half_len) + Vector((0, 0, dz0)), c0 + ELL * half_len + Vector((0, 0, dz0)),
                     c0 + ELL * half_len + Vector((0, 0, dz0 + 0.55)), c0 + ELL * (-half_len) + Vector((0, 0, dz0 + 0.55))]
            bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(c0 + Vector((0, 0, dz0 + 0.275)))
                                  @ Matrix.Rotation(math.radians(PLATE_AZ), 4, "Z")
                                  @ Matrix.Diagonal((2 * half_len, 0.035, 0.55, 1)))
        dry = obj_from_bm("dryer", bm)
        dry.data.materials.append(m_int)
        # remove the part of the separators / dryer in the cut half by a boolean with the same cutter
        apply_bool(seps, body_cuts)
        apply_bool(dry, body_cuts)
        for o in (seps, dry):
            o.modifiers.clear()
            smooth_sharp(o)
            o.data.materials.clear()
            o.data.materials.append(m_int)

    # Real U-tubes of the shown rows (steel), the chosen ones glow with the stream material
    tube_info = build_tubes(mats, z_c, a_max, pitch, row_dm, n_rows, m0)

    for c in (body_cut, head_cut_in, head_cut_out, trench):
        bpy.data.objects.remove(c.obj)
    for o in bores + necks + [hcyl]:
        bpy.data.objects.remove(o)
    return dict(z_c=z_c, a_max=a_max, pitch=pitch, row_dm=row_dm, n_rows=n_rows, m0=m0, m_mean=m_mean, a_in=a_in, a_out=a_out,
                e_in=e_in, e_out=e_out, c_head=c_head, r_head_in=SG_R_HEAD_IN, tubes=tube_info, z_cyl=z_cyl,
                r_up_in=r_up_in, r_low_in=r_low_in, r_wrap=r_wrap, m_trench=m_trench)


def u_tube_points(a, m, z_c, z_base, step=0.2):
    """Centerline of the U-tube whose legs are at n = +a (inlet side) and n = -a, at lane coordinate m."""
    p_in = SG_C + NRM * a + ELL * m
    p_out = SG_C - NRM * a + ELL * m
    pts = [Vector((p_in.x, p_in.y, z_base)), Vector((p_in.x, p_in.y, z_c))]
    n_arc = max(16, int(math.pi * a / 0.08))
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        c = SG_C + NRM * (a * math.cos(ang)) + ELL * m
        pts.append(Vector((c.x, c.y, z_c + a * math.sin(ang))))
    pts += [Vector((p_out.x, p_out.y, z_c)), Vector((p_out.x, p_out.y, z_base))]
    return pts


def build_tubes(mats, z_c, a_max, pitch, row_dm, n_rows, m0):
    lane = Q("sg.tube_lane_half_width", 0.12, "half width of the central tube lane (smallest U-bend radius)")
    z_base = SG_Z_TS1 - 0.04
    bm = bmesh.new()
    bm_hi = bmesh.new()
    zone = OPTS["hi_res_zone"]
    lattice = []
    if OPTS["front_row"]:  # lattice nodes include a = SG_UBEND_MEAN on row 0 (the mean tube)
        a_ref = SG_UBEND_MEAN
        a_first = a_ref - math.floor((a_ref - lane) / pitch) * pitch
    for j in range(n_rows):
        m = m0 + j * row_dm
        if OPTS["front_row"]:
            a = a_first + (pitch / 2 if j % 2 else 0.0)
        else:
            a = lane + ((pitch / 2) if j % 2 else 0.0)
        while math.hypot(a, m) < a_max + 0.02 and a < a_max:
            lattice.append((a, m, j))
            a += pitch
    chosen = {}
    k_total = 9
    targets = [0.30 + (1.36 - 0.30) * k / (k_total - 1) for k in range(k_total)]
    for k, ta in enumerate(targets):
        row = [1, 2, 0, 3, 2, 1, 3, 0, 2][k % 9] % n_rows
        best = min((t for t in lattice if t[2] == row and t[:2] not in chosen.values()), key=lambda t: abs(t[0] - ta))
        chosen[k] = best[:2]
    streams_on = OPTS["streams"] if OPTS["streams"] is not None else ("--no-streams" not in ARGS)
    chosen_set = set(chosen.values()) if streams_on else set()
    for a, m, j in lattice:
        if (a, m) in chosen_set:
            continue
        p_in = SG_C + NRM * a + ELL * m
        if zone is not None and math.hypot(p_in.x - zone[0], p_in.y - zone[1]) < zone[2]:
            pts = resample_uniform(u_tube_points(a, m, z_c, z_base), 0.03)  # smooth tubes, seen at a few centimeters
            tube_bm(bm_hi, thin_straight(pts), TUBE_OD / 2, 40)
            continue
        pts = resample_uniform(u_tube_points(a, m, z_c, z_base), 0.12)
        tube_bm(bm, pts, TUBE_OD / 2, 8)
    ob = obj_from_bm("u_tubes", bm)
    ob.data.materials.append(mats["tube"])
    smooth_sharp(ob)
    if zone is not None:
        hi = obj_from_bm("u_tubes_hi", bm_hi)
        hi.data.materials.append(mats["tube"])
        smooth_sharp(hi)
    else:
        bm_hi.free()
    return chosen


def thin_straight(pts, tol=1e-6):
    """Drop interior points of straight runs (keeps corners): smooth tubes with few rings."""
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        d0 = (pts[i] - pts[i - 1]).normalized()
        d1 = (pts[i + 1] - pts[i]).normalized()
        if (d1 - d0).length > 1e-4:
            out.append(pts[i])
    out.append(pts[-1])
    return out


# ---------------------------------------------------------------------------
# Pump
# ---------------------------------------------------------------------------
def pump_curve(e_p, e_d, disch, b_off=0.0, sweep=1.5 * math.pi):
    """Flow path from the suction end e_p up the neck, spiraling out in the volute, to the discharge e_d.

    Elevations come from pump.suction_z (suction end) and pump.casing_center_z (discharge level)."""
    th_d = math.atan2(disch.y, disch.x)
    rise = PUMP_ZC - PUMP_Z_SUCTION  # suction to casing centre
    h_half = Q("pump.casing_half_height", 0.9, "volute half height")
    z_neck, z_cover = PUMP_Z_SUCTION + 0.40 * rise, PUMP_Z_SUCTION + 0.66 * rise
    z_volute = PUMP_ZC - 0.42 * h_half  # where the spiral enters the volute, it ends at the discharge level
    pts = [e_p, Vector((e_p.x, e_p.y, z_neck)),
           Vector((PUMP_C.x + (e_p.x - PUMP_C.x) * 0.5, PUMP_C.y + (e_p.y - PUMP_C.y) * 0.5, z_cover))]
    n = 9
    for i in range(n):
        f = (i + 1) / n
        rr = 0.12 + 0.70 * f
        th = th_d - sweep * (1 - f)
        pts.append(Vector((PUMP_C.x + rr * math.cos(th), PUMP_C.y + rr * math.sin(th), z_volute + (PUMP_ZC - z_volute) * f + b_off)))
    pts += [e_d - disch * 0.2, e_d]
    out = catmull(pts, 10)
    out[-1] = e_d.copy()
    return out


def build_pump(mats, face_h, disch):
    m_out, m_cut, m_clad, m_int = mats["steel_dark"], mats["cut"], mats["steel_clad"], mats["internals"]
    c = PUMP_C
    z0 = PUMP_Z_SUCTION
    z_top = z0 + PUMP_H
    r_s_in = G("pump.suction_id") / 2
    wall = Q("pump.casing_wall", 0.11, "volute wall thickness")
    r_n = r_s_in + wall
    r_fl = r_n + 0.13
    H = Q("pump.casing_half_height", 0.9, "volute half height")
    R = PUMP_R_CASING
    zc = PUMP_ZC
    r_ci = Q("pump.cover_bore_radius", 0.30, "bore of the pump cover (shaft passage)")
    a_n = math.acos(r_n / R)
    z_b, z_t = zc - H * math.sin(a_n), zc + H * math.sin(a_n)
    ri, hi = R - wall, H - wall
    a_top_in = math.acos(r_ci / ri)
    a_bot_in = math.acos(r_s_in / ri)
    z_collar = z_t + Q("pump.collar_height", 0.45, "collar of the cover")
    prof = [(r_s_in, z0), (r_fl, z0), (r_fl, z0 + 0.14), (r_n, z0 + 0.14), (r_n, z_b)]
    n_e = 48
    prof += [(R * math.cos(-a_n + 2 * a_n * i / n_e), zc + H * math.sin(-a_n + 2 * a_n * i / n_e)) for i in range(1, n_e + 1)]
    prof += [(r_n, z_collar), (r_ci, z_collar), (r_ci, zc + hi * math.sin(a_top_in))]
    prof += [(ri * math.cos(a_top_in - (a_top_in + a_bot_in) * i / n_e), zc + hi * math.sin(a_top_in - (a_top_in + a_bot_in) * i / n_e))
             for i in range(1, n_e + 1)]
    cut = halfspace_cut("pump_cut", c, face_h, z0 - 0.3, z_t + 0.006)
    cas = revolve("pump_casing", prof, 160, origin=Vector((c.x, c.y, 0)))
    apply_bool(cas, [cut])

    def cas_inner(cc):
        rel = cc - Vector((c.x, c.y, zc))
        rr = math.hypot(rel.x, rel.y)
        if cc.z > z_t + 0.01:
            return rr < r_ci + 0.01
        if cc.z < z_b - 0.01:
            return rr < r_s_in + 0.01
        return (rr / (ri + 0.02)) ** 2 + (rel.z / (hi + 0.02)) ** 2 < 1.0
    finish_mesh(cas, [m_out, m_cut, m_clad], [cut], cas_inner, bevel=0.012)

    # Discharge neck through the casing wall (half pipe, same cut as the cold leg)
    d0 = Vector((c.x, c.y, zc)) + disch * 0.5
    neck_pts, neck_t = fillet_polyline([d0, Vector(COLD[0])], 1.0, STEP)
    neck_u = [Z_AXIS.copy() for _ in neck_pts]
    neck = half_pipe("pump_neck", neck_pts, neck_t, neck_u, COLD_RI, COLD_RO + 0.0)
    for m in (m_out, m_cut, m_clad):
        neck.data.materials.append(m)
    smooth_sharp(neck)
    b = neck.modifiers.new("bevel", "BEVEL"); b.width = 0.011; b.segments = 3; b.limit_method = "ANGLE"

    # Motor stand: four posts between the cover and the motor, shaft coupling between them
    z_s0 = z_collar - 0.02
    z_s1 = z_collar + Q("pump.stand_height", 1.55, "motor stand height")
    bm = bmesh.new()
    r_post = Q("pump.stand_radius", 0.62, "radius of the circle of the motor stand posts")
    for k in range(4):
        a = math.radians(45 + 90 * k)
        p = c + Vector((math.cos(a), math.sin(a), 0)) * r_post
        revolve_bm(bm, [(0, z_s0), (0.11, z_s0), (0.11, z_s1), (0, z_s1)], 24, origin=Vector((p.x, p.y, 0)))
    revolve_bm(bm, [(0, zc + 0.25), (0.10, zc + 0.25), (0.10, z_s1 + 0.2), (0, z_s1 + 0.2)], 32, origin=Vector((c.x, c.y, 0)))
    revolve_bm(bm, [(0, z_collar - 0.05), (0.80, z_collar - 0.05), (0.80, z_collar + 0.06), (0.70, z_collar + 0.10), (0, z_collar + 0.10)],
               64, origin=Vector((c.x, c.y, 0)))
    revolve_bm(bm, [(0, z_s0 + 0.55), (0.2, z_s0 + 0.55), (0.2, z_s0 + 1.0), (0, z_s0 + 1.0)], 32, origin=Vector((c.x, c.y, 0)))
    stand = obj_from_bm("pump_stand", bm)
    stand.data.materials.append(m_int)
    smooth_sharp(stand)

    # Flywheel housing, motor with cooling fins, top hat
    r_m = Q("pump.motor_radius", 0.98, "motor stator housing radius")
    z_f1 = z_s1 + Q("pump.flywheel_height", 0.95, "flywheel housing height")
    z_m1 = z_top - Q("pump.top_hat_height", 0.75, "motor top hat (bearing and upper cover)")
    mprof = [(0.0, z_s1 - 0.04), (r_m * 0.80, z_s1 - 0.04), (r_m * 0.80, z_s1), (r_m * 0.9, z_s1 + 0.05),
             (r_m * 0.9, z_f1), (r_m * 0.78, z_f1 + 0.05), (r_m * 0.78, z_f1 + 0.20), (r_m, z_f1 + 0.20)]
    nr = 8
    zz = z_f1 + 0.20
    span = z_m1 - zz
    for i in range(nr):
        za = zz + span * i / nr
        mprof += [(r_m, za + 0.02), (r_m + 0.045, za + 0.05), (r_m + 0.045, za + span / nr * 0.55), (r_m, za + span / nr * 0.62)]
    mprof += [(r_m, z_m1), (r_m * 0.62, z_m1 + 0.06), (r_m * 0.62, z_top - 0.12), (r_m * 0.5, z_top), (0.0, z_top)]
    motor = revolve("pump_motor", mprof, 128, origin=Vector((c.x, c.y, 0)))
    motor.data.materials.append(m_out)
    smooth_sharp(motor)
    b = motor.modifiers.new("bevel", "BEVEL"); b.width = 0.01; b.segments = 2; b.limit_method = "ANGLE"

    # Impeller inside the casing (visible through the cutaway)
    bm = bmesh.new()
    r_imp = Q("pump.impeller_radius", 0.55, "impeller radius")
    revolve_bm(bm, [(0.0, zc + 0.30), (0.16, zc + 0.30), (0.16, zc + 0.12), (r_imp, zc + 0.12), (r_imp, zc + 0.09), (0.12, zc + 0.03),
                    (0.12, zc - 0.05), (0.0, zc - 0.05)], 96, origin=Vector((c.x, c.y, 0)))
    nb = 7
    for k in range(nb):
        a0 = 2 * math.pi * k / nb
        sect = []
        for i in range(13):
            f = i / 12
            rr = 0.14 + (r_imp - 0.14) * f
            aa = a0 - 1.1 * f
            sect.append((c.x + rr * math.cos(aa), c.y + rr * math.sin(aa), zc + 0.09 - (0.17 - 0.1 * f)))
        for i in range(12):
            p0, p1 = sect[i], sect[i + 1]
            vs = [bm.verts.new((p0[0], p0[1], zc + 0.09)), bm.verts.new((p1[0], p1[1], zc + 0.09)),
                  bm.verts.new((p1[0], p1[1], p1[2])), bm.verts.new((p0[0], p0[1], p0[2]))]
            bm.faces.new(vs)
    imp = obj_from_bm("impeller", bm)
    imp.data.materials.append(m_int)
    smooth_sharp(imp, 40)
    bpy.data.objects.remove(cut.obj)
    return dict(z_collar=z_collar, r_s_in=r_s_in)


# ---------------------------------------------------------------------------
# Streams (fake streamlines: temperature colored emission tubes)
# ---------------------------------------------------------------------------
class Streams:
    def __init__(self, radius, sides=8, glow=2.2):
        self.bm = bmesh.new()
        self.cols, self.fades, self.glows = [], [], []
        self.radius, self.sides, self.glow = radius, sides, glow

    def add(self, pts, temps, radius=None, fade_in=0.0, fade_out=0.0, glow=None):
        pts = list(pts)
        radius = radius or self.radius
        glow = glow or self.glow
        cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            cum.append(cum[-1] + (b - a).length)
        total = cum[-1]
        tube_bm(self.bm, pts, radius, self.sides)
        for p, t, s in zip(pts, temps, cum):
            c = temp_color_lin(t)
            f = (smoothstep(0.0, fade_in, s) if fade_in > 0 else 1.0) * (smoothstep(0.0, fade_out, total - s) if fade_out > 0 else 1.0)
            for _ in range(self.sides):
                self.cols.extend((*c, 1.0))
                self.fades.append(f)
                self.glows.append(glow)

    def finish(self, mat):
        ob = obj_from_bm("streamlines", self.bm)
        me = ob.data
        a = me.attributes.new("temp_col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", self.cols)
        a = me.attributes.new("fade", "FLOAT", "POINT"); a.data.foreach_set("value", self.fades)
        a = me.attributes.new("glow", "FLOAT", "POINT"); a.data.foreach_set("value", self.glows)
        me.materials.append(mat)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        return ob


def lerp_list(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def seg_lengths(pts):
    out = [0.0]
    for a, b in zip(pts, pts[1:]):
        out.append(out[-1] + (b - a).length)
    return out


def vessel_path(rnd, e_s, e_h, r_c, phi_c, phi_d, t_hot):
    """One fake streamline from the cold leg end e_s through the vessel to the hot leg start e_h.

    Returns (points, temps) resampled every 0.03 m, ends exactly on e_s and e_h.
    """
    u_in, tv_in = radial(A_IN), tangential(A_IN)
    u_out, tv_out = radial(A_OUT), tangential(A_OUT)
    lo, vo = e_s.dot(tv_in), e_s.z
    lo2, vo2 = e_h.dot(tv_out), e_h.z
    t_noise = T_COLD_N + rnd.uniform(0.0, 0.03)  # cosmetic spread between the filaments
    Pp, T = [], []

    def add(p, t):
        Pp.append(p)
        T.append(t)

    add(e_s, t_noise)
    add(u_in * 2.62 + tv_in * lo + Z_AXIS * vo, t_noise)
    rd = rnd.uniform(2.02, 2.12)
    a0 = A_IN + math.degrees(lo / rd)
    add(cyl(rd, a0, vo - 0.14), t_noise)
    for z, w in ((-0.9, 0.45), (-2.0, 0.8), (-3.3, 0.95), (-4.5, 1.0), (-5.3, 1.0)):
        add(cyl(rd, a0 + (phi_d - a0) * w, z), t_noise)
    rho = rd - 0.2
    plenum = [g for g in (62, 44, 30) if rho * math.sin(math.radians(g)) > r_c + 0.3]
    for k, g in enumerate(plenum):
        w = (k + 1) / (len(plenum) + 2)
        gr = math.radians(g)
        add(cyl(rho * math.sin(gr), phi_d + (phi_c - phi_d) * w, ZC_BOT - rho * math.cos(gr)), t_noise)
    rt = r_c + 0.12
    add(cyl(rt, phi_d + (phi_c - phi_d) * 0.85, ZC_BOT - math.sqrt(max(rho ** 2 - rt ** 2, 0.0)) + 0.18), t_noise)
    add(cyl(r_c, phi_c, G("internals.lower_support_plate_z0") - 0.05), t_noise)
    # core exit temperature of this filament: the 1D core exit value at the axis, cooler towards the edge (cosmetic radial spread)
    t_max = T_CORE_OUT_N - 0.2 * (1.0 - math.cos(r_c / CORE_R * math.pi / 2)) + rnd.uniform(-0.03, 0.03)
    ph = rnd.uniform(0, 6.28)
    for k in range(15):
        z = CORE_Z0 + (CORE_Z1 - CORE_Z0) * k / 14
        s = (z - CORE_Z0) / (CORE_Z1 - CORE_Z0)
        wig = 0.25 * math.sin(ph + 7 * s)
        add(cyl(r_c + 0.012 * math.cos(ph + 5 * s), phi_c + wig, z), t_noise + (t_max - t_noise) * (0.5 * (1 - math.cos(math.pi * s))) ** 0.65)
    a_end = A_OUT - math.degrees(lo2 / 1.95)
    z_up = G("internals.upper_core_plate_z1") + 0.2
    add(cyl(r_c, phi_c, z_up), t_max)
    for z, w, wt in ((-0.55, 0.3, 0.35), (vo2 * 0.5 - 0.2, 0.72, 0.65)):
        add(cyl(r_c + (1.7 - r_c) * w, phi_c + (a_end - phi_c) * w, z + (vo2 - 0.0) * w), t_max + (t_hot - t_max) * wt)
    add(cyl(1.95, a_end, vo2), t_max + (t_hot - t_max) * 0.85)
    add(u_out * 2.62 + tv_out * lo2 + Z_AXIS * vo2, t_hot)
    add(e_h, t_hot)
    pts = catmull(Pp, 20)
    # temperatures: interpolate per control point index
    n_per = 20
    temps = []
    for i in range(len(pts)):
        k = min(i // n_per, len(T) - 2)
        w = (i - k * n_per) / n_per
        temps.append(T[k] + (T[k + 1] - T[k]) * min(w, 1.0))
    pts[-1] = e_h.copy()
    return pts, temps


# ---------------------------------------------------------------------------
# Scene assembly
# ---------------------------------------------------------------------------
def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mats = make_materials()
    face_h = Vector((math.cos(math.radians(CFG["face_az"])), math.sin(math.radians(CFG["face_az"])), 0))

    cuts = build_vessel(mats)
    build_core(mats, cuts)

    hot = Pipe("hot_leg", HOT, G("piping.hot_leg_bend_radius"), HOT_RI, HOT_RO, face_h)
    cross = Pipe("crossover_leg", CROSS, G("piping.crossover_leg_bend_radius"), CROSS_RI, CROSS_RO, face_h)
    cold = Pipe("cold_leg", COLD, G("piping.cold_leg_bend_radius"), COLD_RI, COLD_RO, face_h)
    if CFG.get("vessel_only"):
        hot.truncate(keep_first=CFG["stub_len"])
        cold.truncate(keep_last=CFG["stub_len"])
        for p in (hot, cold):
            p.build(mats)
        sg = pump = None
    else:
        for p in (hot, cross, cold):
            p.build(mats)
        sg = build_sg(mats)
        disch = (Vector(COLD[0]) - Vector((PUMP_C.x, PUMP_C.y, COLD[0][2]))).normalized()
        pump = build_pump(mats, face_h, disch)
    disch = (Vector(COLD[0]) - Vector((PUMP_C.x, PUMP_C.y, COLD[0][2]))).normalized()

    if (OPTS["streams"] if OPTS["streams"] is not None else "--no-streams" not in ARGS):
        build_streams(mats, hot, cross, cold, sg, pump, disch)
    return sc, hot, cross, cold, sg, pump


def chamber_in_path(sg, e_end, p_in, z_end):
    """Hot leg end -> inlet chamber of the channel head -> bottom of a tube leg at p_in."""
    base = Vector((p_in.x, p_in.y, SG_Z_TS0 - 0.05))
    chord = (base - e_end).length
    curve = hermite(e_end, sg["a_in"] * chord * 0.9, base, Vector((0, 0, 1)) * chord * 0.8, 24)
    return curve + [Vector((p_in.x, p_in.y, z_end))]


def chamber_out_path(sg, p_out, x0, z_start):
    """Top of the outlet tube leg -> outlet chamber -> start of the crossover leg."""
    base = Vector((p_out.x, p_out.y, SG_Z_TS0 - 0.05))
    chord = (x0 - base).length
    curve = hermite(base, Vector((0, 0, -1)) * chord * 0.8, x0, -sg["a_out"] * chord * 0.9, 24)
    return [Vector((p_out.x, p_out.y, z_start))] + curve


def build_streams(mats, hot, cross, cold, sg, pump, disch):
    rnd = random.Random(11)
    st = Streams(CFG["stream_r"])
    vessel_only = sg is None
    k_total = 9
    r_off = 0.62 * min(HOT_RI, CROSS_RI, COLD_RI)
    offs = [(-0.55, 0.0), (-0.42, 0.34), (-0.42, -0.34), (-0.7, 0.16), (-0.7, -0.16), (-0.12, 0.5), (-0.12, -0.5), (-0.28, 0.0), (0.05, 0.0)]
    t_hot, t_cold = T_HOT_N, T_COLD_N

    def cool(n, t0, t1):
        return [t0 + (t1 - t0) * 0.5 * (1 - math.cos(math.pi * i / max(n - 1, 1))) for i in range(n)]

    # assign the U-tubes to the pipe filaments so that the paths in the channel head do not cross
    tube_of = {k: sg["tubes"][k] for k in range(k_total)} if sg else {}
    if sg:
        import itertools
        e_in = [hot.offset_point(len(hot.pts) - 1, offs[k][0] * r_off / 0.7, offs[k][1] * r_off / 0.7) for k in range(k_total)]
        e_ou = [cross.offset_point(0, offs[k][0] * r_off / 0.7, offs[k][1] * r_off / 0.7) for k in range(k_total)]
        tubes = [sg["tubes"][k] for k in range(k_total)]
        c_in = [[(e_in[k] - Vector((*(SG_C + NRM * a + ELL * m).to_2d(), SG_Z_TS0))).length_squared for (a, m) in tubes] for k in range(k_total)]
        c_ou = [[(e_ou[k] - Vector((*(SG_C - NRM * a + ELL * m).to_2d(), SG_Z_TS0))).length_squared for (a, m) in tubes] for k in range(k_total)]
        best, best_c = None, 1e18
        for perm in itertools.permutations(range(k_total)):
            c = sum(c_in[k][perm[k]] + c_ou[k][perm[k]] for k in range(k_total))
            if c < best_c:
                best, best_c = perm, c
        tube_of = {k: tubes[best[k]] for k in range(k_total)}
    for k in range(k_total):
        a_o, b_o = offs[k][0] * r_off / 0.7, offs[k][1] * r_off / 0.7
        e_s = cold.offset_point(len(cold.pts) - 1, a_o, b_o)
        e_h = hot.offset_point(0, a_o, b_o)
        r_c = rnd.uniform(0.45, 1.55)
        phi_c = rnd.uniform(CUT_AZ[0] + 25, CUT_AZ[1] - 18)
        phi_d = rnd.uniform(CUT_AZ[0] + 12, A_IN - 8)
        v_pts, v_t = vessel_path(rnd, e_s, e_h, r_c, phi_c, phi_d, t_hot)
        c_pts = cold.offset_path(a_o, b_o)
        h_pts = hot.offset_path(a_o, b_o)
        parts = [(c_pts, [t_cold] * len(c_pts)), (v_pts, v_t), (h_pts, [t_hot] * len(h_pts))]
        if not vessel_only:
            z_c = sg["z_c"]
            a_t, m_t = tube_of[k]
            p_in = SG_C + NRM * a_t + ELL * m_t
            p_out = SG_C - NRM * a_t + ELL * m_t
            ch_in = chamber_in_path(sg, h_pts[-1], p_in, SG_Z_TS1 - 0.04)
            tube = resample_uniform(u_tube_points(a_t, m_t, z_c, SG_Z_TS1 - 0.04), 0.06)
            x_pts = cross.offset_path(a_o, b_o)
            ch_out = chamber_out_path(sg, p_out, x_pts[0], SG_Z_TS1 - 0.04)
            pump_pts = pump_curve(x_pts[-1], c_pts[0], disch, b_o * 0.2)
            parts += [(ch_in, [t_hot] * len(ch_in)), (tube, cool(len(tube), t_hot, t_cold)),
                      (ch_out, [t_cold] * len(ch_out)), (x_pts, [t_cold] * len(x_pts)), (pump_pts, [t_cold] * len(pump_pts))]
        allp, allt = [], []
        for pts_, ts_ in parts:
            for p_, t_ in zip(pts_, ts_):
                if allp and (allp[-1] - p_).length < 1e-5:
                    continue
                allp.append(p_)
                allt.append(t_)
        if vessel_only:
            st.add(allp, allt, fade_in=0.8, fade_out=0.8)
        else:
            st.add(allp, allt)
    st.finish(mats["stream"])


def centerline_paths(hot, cross, cold, sg, pump_info):
    """out/loop_paths.json: centerlines of the blender-owned segments, flow order, every 0.05 m."""
    c_head = sg["c_head"]
    # mean tube: bend radius ubend_radius_mean, straight legs sized so that the length above the tubesheet top
    # (2 legs + semicircle) is mean_tube_length_above_tubesheet; the path starts at the tubesheet bottom
    a_t = SG_UBEND_MEAN
    leg = 0.5 * (SG_TUBE_LEN - math.pi * a_t)
    z_c_mean = SG_Z_TS1 + leg
    m_t = sg["m_mean"]
    p_in = SG_C + NRM * a_t + ELL * m_t
    p_out = SG_C - NRM * a_t + ELL * m_t
    h_end = hot.pts[-1]
    ch_in = chamber_in_path(sg, h_end, p_in, SG_Z_TS0)
    tube_pts = u_tube_points(a_t, m_t, z_c_mean, SG_Z_TS0)
    ch_out = chamber_out_path(sg, p_out, cross.pts[0], SG_Z_TS0)
    disch = (Vector(COLD[0]) - Vector((PUMP_C.x, PUMP_C.y, COLD[0][2]))).normalized()
    pump_pts = pump_curve(cross.pts[-1], cold.pts[0], disch)
    segs = {
        "pump": pump_pts, "cold_leg": cold.pts, "hot_leg": hot.pts, "sg_inlet_plenum": ch_in,
        "sg_tubes": tube_pts, "sg_outlet_plenum": ch_out, "crossover_leg": cross.pts,
    }
    out = {"frame": "geometry.json", "step_m": STEP, "segments": {}}
    for name, pts in segs.items():
        rs = resample_uniform(pts, STEP)
        out["segments"][name] = [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in rs]
    return out


def setup_camera(sc):
    az, el, dist = math.radians(CFG["az"]), math.radians(CFG["el"]), CFG["dist"]
    target = Vector(CFG["target"])
    cam_d = bpy.data.cameras.new("cam")
    cam_d.lens = CFG["lens"]
    cam_d.sensor_fit = "VERTICAL"
    cam_d.sensor_height = 36.0
    cam_d.clip_end = 400.0
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    cam.location = target + Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist
    look_at(cam, target)
    sc.camera = cam
    light_rig(target, CFG["az"], CFG["light_scale"], cam.location, float(arg("--gain", CFG.get("gain", 1.0))))


def main():
    sc, hot, cross, cold, sg, pump = build_scene()
    if sg is not None:
        paths = centerline_paths(hot, cross, cold, sg, pump)
        os.makedirs(os.path.join(L3.ROOT, "out"), exist_ok=True)
        with open(os.path.join(L3.ROOT, "out", "loop_paths.json"), "w") as fh:
            json.dump(paths, fh)
    if "--dump-params" in ARGS:
        Q.dump()
    if "--debug-mat" in ARGS:
        for ob in bpy.data.objects:
            if ob.name.startswith(("wrapper", "u_tubes", "sg_")):
                print("[mat]", ob.name, [m.name if m else None for m in ob.data.materials], len(ob.data.polygons), ob.modifiers.keys())
    if "--debug-ray2" in ARGS:
        dg = bpy.context.evaluated_depsgraph_get()
        for z in (5.0, 9.0):
            o = Vector((SG_C.x, SG_C.y, z)) - ELL * 3.0
            hits = []
            for _ in range(8):
                ok, loc, nrm, idx, ob, mat = sc.ray_cast(dg, o, ELL)
                if not ok:
                    break
                hits.append((ob.name, round((loc - Vector((SG_C.x, SG_C.y, z))).dot(ELL), 3)))
                o = loc + ELL * 1e-4
            print("[ray2]", z, hits)
    if "--debug-ray" in ARGS:
        ob = bpy.data.objects["sg_head"]
        for off in (0.0, 0.1, 0.25):
            o = sg["e_in"] - sg["a_in"] * 0.3 + Vector((0, 1, 0)) * off
            d = sg["a_in"]
            hits = []
            for _ in range(4):
                ok, loc, nrm, idx = ob.ray_cast(o, d)
                if not ok:
                    break
                hits.append((round((loc - sg["e_in"]).dot(d), 3), idx))
                o = loc + d * 1e-4
            print("[ray]", off, hits)
    if "--no-render" in ARGS:
        print("[loop] built, no render")
        return
    setup_camera(sc)
    samples = int(arg("--samples", 160 if PREVIEW else 1000))
    setup_render(sc, PAL, PREVIEW, (2160, 2700), samples)

    cmap = [[l2s(c) for c in temp_color_lin(i / 255)] for i in range(256)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(os.path.join(os.path.dirname(OUT), "colormap.json"), "w") as fh:
        json.dump(cmap, fh)
    sc.render.filepath = OUT
    bpy.ops.render.render(write_still=True)
    print("[loop] wrote", OUT)


if not os.environ.get("PWR_NO_MAIN"):  # animate.py imports this module and sets PWR_NO_MAIN
    main()
