"""1D thermal-hydraulic model of loop 1 of a 4-loop PWR.

Run: model1d/.venv/bin/python model1d/loop1d.py  -> writes out/loop1d.json
"""
import json
import math
import os
import sys

import numpy as np
from iapws import IAPWS97

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pwr.geom import G  # noqa: E402

with open(os.path.join(HERE, "params.json"), encoding="utf-8") as fh:
    _PARAMS = json.load(fh)


def PR(key):
    node = _PARAMS
    for part in key.split("."):
        node = node[part]
    return node["v"]


P_MPA = G("thermal_hydraulics.pressure") / 1e6
T_COLD = G("thermal_hydraulics.t_cold")
T_HOT = G("thermal_hydraulics.t_hot")
M_LOOP = G("thermal_hydraulics.mass_flow_loop")
M_TOTAL = G("thermal_hydraulics.mass_flow_total")
BYPASS = G("thermal_hydraulics.core_bypass_fraction")
N_LOOPS = 4


def state_th(t_c):
    s = IAPWS97(P=P_MPA, T=t_c + 273.15)
    return s.h, s.rho


H_COLD, RHO_COLD = state_th(T_COLD)
H_HOT, RHO_HOT = state_th(T_HOT)

# Lookup table enthalpy (kJ/kg) -> (T degC, rho) at loop pressure
_H_GRID = np.linspace(H_COLD - 20, H_HOT + 120, 300)
_T_GRID = np.empty_like(_H_GRID)
_RHO_GRID = np.empty_like(_H_GRID)
for _i, _h in enumerate(_H_GRID):
    _s = IAPWS97(P=P_MPA, h=_h)
    _T_GRID[_i] = _s.T - 273.15
    _RHO_GRID[_i] = _s.rho


def T_of_h(h):
    return np.interp(h, _H_GRID, _T_GRID)


def rho_of_h(h):
    return np.interp(h, _H_GRID, _RHO_GRID)


def core_heat_fraction(z, z_bottom, height, extrap):
    """Cumulative fraction (0..1) of the core heat released below elevation z (chopped cosine over the active height)."""
    he = height + 2 * extrap
    a = math.pi * height / he
    s = np.clip((np.asarray(z, float) - z_bottom) / height, 0.0, 1.0)
    return (np.sin(a * (s - 0.5)) + math.sin(a / 2)) / (2 * math.sin(a / 2))


def pipe_length(points, bend_radius):
    """Length of a polyline whose corners are rounded with arcs: same rule as blender/lib3d.py `fillet_polyline`.

    The tangent length of a bend is bend_radius * tan(turn / 2), limited to 0.999 x the available straight part
    (a whole end segment, half of an inner segment); the arc then has the reduced radius."""
    pts = np.array(points, float)
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    n = len(pts)
    total = segs.sum()
    for i in range(1, n - 1):
        a = (pts[i] - pts[i - 1]) / segs[i - 1]
        b = (pts[i + 1] - pts[i]) / segs[i]
        turn = math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))
        if turn < 1e-4:
            continue
        lim = min(segs[i - 1] * (1.0 if i - 1 == 0 else 0.5), segs[i] * (1.0 if i == n - 2 else 0.5)) * 0.999
        tan_len = min(bend_radius * math.tan(turn / 2), lim)
        r_eff = tan_len / math.tan(turn / 2)
        total += -2 * tan_len + r_eff * turn
    return total


def polyline_length(points):
    pts = np.array(points, float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def loop_paths_length(name):
    """Arc length (m) of a blender-owned segment in out/loop_paths.json (centerline of the 3D model)."""
    path = os.path.join(ROOT, "out", "loop_paths.json")
    with open(path, encoding="utf-8") as fh:
        return polyline_length(json.load(fh)["segments"][name])


def cfd_vessel_paths():
    """CFD lines of loop 1 that exit through outlet_1: median length and time per segment, and the median total time.

    Segment boundaries are the CFD ones (cfd/to_json.py segment_of): inlet nozzle from the end plane to the vessel inner
    radius; downcomer; lower plenum below the core plates; core between the lower and upper core plates; upper plenum up to
    the outlet nozzle, which starts at the barrel inner radius.
    """
    path = os.path.join(ROOT, "out", "cfd", "streamlines.json")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    stats = data["outlet_1_segment_stats"]
    times = [l["time_s"][-1] for l in data["lines"] if l["seed"] == "inlet_1" and l.get("exit_outlet") == 1]
    return stats, float(np.median(times)), len(times)


def vessel_profile():
    """Water temperature and density along the vessel height, for the CFD post-processing (velocity density correction).

    Cold below the active core, chopped-cosine enthalpy rise inside the active height, t_hot above the core
    (core exit plus bypass mixing), as in the 1D segments. Returned in the loop1d.json key `vessel_profile`.
    """
    dh_core = M_TOTAL * (H_HOT - H_COLD) / ((1 - BYPASS) * M_TOTAL)
    z0, z1 = G("internals.lower_core_plate_z"), G("internals.upper_core_plate_z0")
    z_act, h_act = G("core.active_bottom_z"), G("core.active_height")
    zs = np.linspace(z0, z1, 80)
    h = H_COLD + dh_core * core_heat_fraction(zs, z_act, h_act, PR("core_power_shape.extrapolation_length"))
    return {
        "z_m": [round(float(z), 4) for z in zs],
        "t_c": [round(float(T_of_h(x)), 3) for x in h],
        "rho": [round(float(rho_of_h(x)), 3) for x in h],
        "t_cold_c": T_COLD, "rho_cold": round(float(RHO_COLD), 3),
        "t_hot_c": T_HOT, "rho_hot": round(float(RHO_HOT), 3),
        "note": "T(z) inside the core between the plates; below z[0] use t_cold, above z[-1] use t_hot (mixed vessel outlet)",
    }


class Segment:
    """Constant-area path with flow m(s) [kg/s] and enthalpy h(s) [kJ/kg], s in 0..1."""

    def __init__(self, name, label_fr, length, area, mass_flow, h_of_s, mult):
        self.name, self.label_fr = name, label_fr
        self.length, self.area = length, area
        self.mass_flow = mass_flow  # callable s -> kg/s through the full area
        self.h_of_s = h_of_s
        self.mult = mult  # number of parallel copies in the whole RCS (volume check)
        self.s_grid = np.linspace(0.0, 1.0, 2001)
        h = self.h_of_s(self.s_grid)
        self.u = self.mass_flow(self.s_grid) / (rho_of_h(h) * area)
        ds = np.diff(self.s_grid)
        inv = length / self.u
        self.cum_t = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * ds)])
        self.transit = self.cum_t[-1]
        self.volume = length * area

    def temp(self, s):
        return float(T_of_h(self.h_of_s(np.asarray(s))))


def build_segments(vessel_stats):
    """vessel_stats: CFD median length per vessel segment (cfd_vessel_paths)."""
    segs = []
    vlen = lambda name: vessel_stats[name]["median_length_m"]  # noqa: E731
    const = lambda v: (lambda s: np.full_like(np.asarray(s, float), v))
    h_cold_f, h_hot_f = const(H_COLD), const(H_HOT)
    m_loop_f = const(M_LOOP)
    m_tot_f = const(M_TOTAL)

    # Energy: heat that brings the mixed vessel outlet exactly to t_hot
    q_eff_total = M_TOTAL * (H_HOT - H_COLD)  # kW
    m_core_total = (1 - BYPASS) * M_TOTAL
    dh_core = q_eff_total / m_core_total
    h_core_out = H_COLD + dh_core

    # Pump
    pump_len = loop_paths_length("pump")  # centerline of the 3D pump model (suction to discharge)
    pump_area = PR("pump.internal_volume") / pump_len
    segs.append(Segment("pump", "pompe primaire", pump_len, pump_area, m_loop_f, h_cold_f, 4))
    # Cold leg
    cl_len = pipe_length(G("piping.cold_leg_points"), G("piping.cold_leg_bend_radius"))
    cl_area = math.pi / 4 * G("piping.cold_leg_id") ** 2
    segs.append(Segment("cold_leg", "branche froide", cl_len, cl_area, m_loop_f, h_cold_f, 4))
    # Inlet nozzle: from nozzle end radius to vessel inner radius
    in_len = vlen("inlet_nozzle")
    in_area = math.pi / 4 * G("vessel.inlet_nozzle_id") ** 2
    segs.append(Segment("inlet_nozzle", "tubulure d'entrée", in_len, in_area, m_loop_f, h_cold_f, 4))
    # Downcomer (full annulus, total flow)
    dc_len = vlen("downcomer")
    dc_area = math.pi * (G("vessel.inner_radius") ** 2 - G("internals.barrel_outer_radius") ** 2)
    segs.append(Segment("downcomer", "descente annulaire", dc_len, dc_area, m_tot_f, h_cold_f, 1))
    # Lower plenum: spherical cap below barrel bottom + cylinder up to lower core plate
    r_head = G("vessel.inner_radius")
    cap_h = G("internals.barrel_bottom_z") - (G("vessel.bottom_head_center_z") - r_head)
    cap_v = math.pi * cap_h ** 2 * (3 * r_head - cap_h) / 3
    cyl_v = math.pi * G("internals.barrel_inner_radius") ** 2 * (
        G("internals.lower_core_plate_z") - G("internals.barrel_bottom_z"))
    lp_vol = (cap_v + cyl_v) * PR("lengths_in_vessel.lower_plenum_water_fraction")
    lp_len = vlen("lower_plenum")
    segs.append(Segment("lower_plenum", "fond de cuve", lp_len, lp_vol / lp_len, m_tot_f, h_cold_f, 1))
    # Core
    cp = "core_flow_area."
    cell = G("core.assembly_pitch") ** 2
    rods = PR(cp + "rods_per_assembly") * math.pi / 4 * PR(cp + "rod_outer_diameter") ** 2
    thim = PR(cp + "thimbles_per_assembly") * math.pi / 4 * PR(cp + "thimble_outer_diameter") ** 2
    core_area = (cell - rods - thim) * G("core.assembly_count")
    core_len = vlen("core")  # CFD path between the lower and upper core plates
    z_plate0, z_plate1 = G("internals.lower_core_plate_z"), G("internals.upper_core_plate_z0")
    z_act, h_act = G("core.active_bottom_z"), G("core.active_height")
    extrap = PR("core_power_shape.extrapolation_length")

    def h_core(s):
        """Enthalpy along the core path: s = 0..1 between the plates, heat released over the active height only."""
        z = z_plate0 + np.asarray(s, float) * (z_plate1 - z_plate0)
        return H_COLD + dh_core * core_heat_fraction(z, z_act, h_act, extrap)

    m_core_f = const(m_core_total)
    segs.append(Segment("core", "cœur", core_len, core_area, m_core_f, h_core, 1))
    # Upper plenum: core flow + bypass mix in, mixed flow out
    up_len = vlen("upper_plenum")
    up_area = math.pi * G("internals.barrel_inner_radius") ** 2 * PR("lengths_in_vessel.upper_plenum_fill_factor")
    h_up = lambda s: h_core_out + (H_HOT - h_core_out) * np.asarray(s, float)
    m_up = lambda s: m_core_total + (M_TOTAL - m_core_total) * np.asarray(s, float)
    segs.append(Segment("upper_plenum", "plénum supérieur", up_len, up_area, m_up, h_up, 1))
    # Outlet nozzle
    out_len = vlen("outlet_nozzle")
    out_area = math.pi / 4 * G("vessel.outlet_nozzle_id") ** 2
    segs.append(Segment("outlet_nozzle", "tubulure de sortie", out_len, out_area, m_loop_f, h_hot_f, 4))
    # Hot leg
    hl_len = pipe_length(G("piping.hot_leg_points"), G("piping.hot_leg_bend_radius"))
    hl_area = math.pi / 4 * G("piping.hot_leg_id") ** 2
    segs.append(Segment("hot_leg", "branche chaude", hl_len, hl_area, m_loop_f, h_hot_f, 4))
    # SG plenums and tubes
    r_ch = G("steam_generator.channel_head_inner_radius")
    plenum_vol = 0.5 * (2 / 3) * math.pi * r_ch ** 3
    plenum_len = PR("steam_generator.plenum_path_length_factor") * r_ch
    segs.append(Segment("sg_inlet_plenum", "boîte à eau d'entrée", plenum_len, plenum_vol / plenum_len,
                        m_loop_f, h_hot_f, 4))
    tube_id = G("steam_generator.tube_od") - 2 * G("steam_generator.tube_wall")
    tube_area = G("steam_generator.tube_count") * math.pi / 4 * tube_id ** 2
    tube_len = G("steam_generator.mean_tube_length_above_tubesheet") + 2 * G("steam_generator.tubesheet_thickness")
    h_sg = lambda s: H_HOT + (H_COLD - H_HOT) * np.asarray(s, float)
    segs.append(Segment("sg_tubes", "tubes en U", tube_len, tube_area, m_loop_f, h_sg, 4))
    segs.append(Segment("sg_outlet_plenum", "boîte à eau de sortie", plenum_len, plenum_vol / plenum_len,
                        m_loop_f, h_cold_f, 4))
    # Crossover leg
    co_len = pipe_length(G("piping.crossover_leg_points"), G("piping.crossover_leg_bend_radius"))
    co_area = math.pi / 4 * G("piping.crossover_leg_id") ** 2
    segs.append(Segment("crossover_leg", "branche en U", co_len, co_area, m_loop_f, h_cold_f, 4))
    return segs, h_core_out


def merge_profile_only():
    """Add `vessel_profile` to out/loop1d.json without the full model (the CFD post-processing needs it, and the full
    model needs the CFD lines: this breaks the circle for a fresh run)."""
    path = os.path.join(ROOT, "out", "loop1d.json")
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    data["vessel_profile"] = vessel_profile()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    print("wrote vessel_profile to", path)


def main():
    if "--profile-only" in sys.argv:
        merge_profile_only()
        return
    vessel_stats, cfd_time_median, cfd_n_lines = cfd_vessel_paths()
    segs, h_core_out = build_segments(vessel_stats)
    t = 0.0
    for sg in segs:
        sg.t_enter, sg.t_exit = t, t + sg.transit
        t = sg.t_exit
    loop_time = t

    # Molecule samples every dt_s
    dt = PR("sampling.dt_s")
    samples = []
    n = int(math.floor(loop_time / dt)) + 1
    for k in range(n):
        tk = k * dt
        idx = next((i for i, s in enumerate(segs) if tk < s.t_exit), len(segs) - 1)
        sg = segs[idx]
        s_frac = float(np.interp(tk - sg.t_enter, sg.cum_t, sg.s_grid))
        samples.append([round(tk, 4), idx, round(s_frac, 6), round(sg.temp(s_frac), 3)])

    # N-16: produced in the core, decays after the core exit (reference 1.0 at core exit)
    half = G("n16.half_life")
    by = {s.name: s for s in segs}
    t_core_exit = by["core"].t_exit

    def frac_at(t_abs):
        dtm = t_abs - t_core_exit
        return 0.5 ** (dtm / half)

    n16 = {
        "core_exit": frac_at(by["core"].t_exit),
        "outlet_nozzle": frac_at(by["outlet_nozzle"].t_exit),
        "sg_inlet": frac_at(by["hot_leg"].t_exit),
        "sg_outlet": frac_at(by["sg_outlet_plenum"].t_exit),
        "pump": frac_at(loop_time + by["pump"].t_exit),
        "vessel_inlet": frac_at(loop_time + by["cold_leg"].t_exit),
    }

    # Checks
    loop_vol = sum(s.volume * s.mult for s in segs if s.mult == 4)
    vessel_vol = sum(s.volume for s in segs if s.mult == 1)
    modeled = loop_vol + vessel_vol
    target = G("thermal_hydraulics.rcs_volume") - PR("sampling.pressurizer_volume")
    path_err_vol = (modeled - target) / target
    # Primary check: vessel-only volume = table vessel water volume (includes bypass, head dome,
    # internals gaps that the single molecule path does not cross)
    alt_vol = loop_vol + G("vessel.water_volume")
    err_vol = (alt_vol - target) / target
    q_bal = M_TOTAL * (H_HOT - H_COLD) * 1e3
    q_core = G("core.thermal_power")
    err_q = (q_bal - q_core) / q_core
    pip_vol = sum(s.volume * 4 for s in segs if s.name in ("cold_leg", "hot_leg", "crossover_leg"))
    vessel_names = ("inlet_nozzle", "downcomer", "lower_plenum", "core", "upper_plenum", "outlet_nozzle")
    by_name = {s.name: s for s in segs}
    vessel_time = sum(by_name[n_].transit for n_ in vessel_names)
    err_vessel_time = (vessel_time - cfd_time_median) / cfd_time_median
    path_check = {}
    for name_, pts_key, bend_key in (("hot_leg", "piping.hot_leg_points", "piping.hot_leg_bend_radius"),
                                     ("crossover_leg", "piping.crossover_leg_points", "piping.crossover_leg_bend_radius"),
                                     ("cold_leg", "piping.cold_leg_points", "piping.cold_leg_bend_radius")):
        l_blender = loop_paths_length(name_)
        path_check[name_] = {"model_m": by_name[name_].length, "loop_paths_m": l_blender,
                             "error": (by_name[name_].length - l_blender) / l_blender}
    max_path_err = max(abs(v["error"]) for v in path_check.values())
    checks = {
        "volume": {"modeled_m3": alt_vol, "target_m3": target, "error": err_vol,
                   "path_only_modeled_m3": modeled, "path_only_error": path_err_vol,
                   "piping_model_m3": pip_vol, "piping_table_m3": G("thermal_hydraulics.piping_volume_4_loops")},
        "energy": {"m_dh_MW": q_bal / 1e6, "core_MW": q_core / 1e6, "error": err_q},
        "loop_time_s": loop_time,
        "vessel_time": {"model_s": vessel_time, "cfd_median_outlet_1_s": cfd_time_median, "cfd_lines": cfd_n_lines,
                        "error": err_vessel_time,
                        "per_segment_model_s": {n_: by_name[n_].transit for n_ in vessel_names},
                        "per_segment_cfd_median_s": {n_: vessel_stats[n_]["median_time_s"] for n_ in vessel_names}},
        "pipe_lengths_vs_loop_paths": path_check,
        "sg_primary_volume": {"model_m3": by_name["sg_tubes"].volume + by_name["sg_inlet_plenum"].volume + by_name["sg_outlet_plenum"].volume,
                              "table_m3": G("steam_generator.primary_volume")},
    }

    print(f"{'segment':<18}{'L [m]':>8}{'A [m2]':>9}{'V [m3]':>9}{'u_in':>7}{'u_out':>7}"
          f"{'T_in':>8}{'T_out':>8}{'transit':>9}{'t_enter':>9}{'t_exit':>8}")
    out_segments = []
    for sg in segs:
        d = {
            "name": sg.name, "label_fr": sg.label_fr,
            "length_m": round(sg.length, 4), "area_m2": round(sg.area, 5), "volume_m3": round(sg.volume, 4),
            "rho_in": round(float(rho_of_h(sg.h_of_s(0.0))), 2), "rho_out": round(float(rho_of_h(sg.h_of_s(1.0))), 2),
            "u_in_ms": round(float(sg.u[0]), 4), "u_out_ms": round(float(sg.u[-1]), 4),
            "t_in_c": round(sg.temp(0.0), 2), "t_out_c": round(sg.temp(1.0), 2),
            "transit_s": round(sg.transit, 4), "t_enter_s": round(sg.t_enter, 4), "t_exit_s": round(sg.t_exit, 4),
        }
        out_segments.append(d)
        print(f"{sg.name:<18}{d['length_m']:>8.2f}{d['area_m2']:>9.3f}{d['volume_m3']:>9.2f}{d['u_in_ms']:>7.2f}"
              f"{d['u_out_ms']:>7.2f}{d['t_in_c']:>8.1f}{d['t_out_c']:>8.1f}{d['transit_s']:>9.3f}"
              f"{d['t_enter_s']:>9.2f}{d['t_exit_s']:>8.2f}")
    print(f"\nCore outlet (before mixing): {float(T_of_h(h_core_out)):.1f} degC")
    print("N-16 fraction remaining:", {k: round(float(v), 3) for k, v in n16.items()})
    print("\nCHECK 1 volume: 4 x loop segments + table vessel water volume (%.1f) = %.1f m3 vs target %.1f m3 "
          "(RCS - pressurizer) -> %+.1f %%  [limit 15 %%] %s"
          % (G("vessel.water_volume"), alt_vol, target, 100 * err_vol, "PASS" if abs(err_vol) <= 0.15 else "FAIL"))
    print("        path-only variant (modeled vessel segments %.1f m3): %.1f m3 -> %+.1f %%"
          % (vessel_vol, modeled, 100 * path_err_vol))
    print("CHECK 2 energy: m x dh = %.0f MW vs core %.0f MW -> %+.2f %%  [limit 3 %%] %s"
          % (q_bal / 1e6, q_core / 1e6, 100 * err_q, "PASS" if abs(err_q) <= 0.03 else "FAIL"))
    print("CHECK 3 loop time: %.2f s  [expected 10 to 15 s] %s"
          % (loop_time, "PASS" if 10 <= loop_time <= 15 else "OUT OF RANGE"))
    print("CHECK 4 vessel time (inlet nozzle to outlet nozzle): model %.2f s vs CFD median of the %d outlet_1 lines %.2f s -> %+.1f %%  [limit 15 %%] %s"
          % (vessel_time, cfd_n_lines, cfd_time_median, 100 * err_vessel_time, "PASS" if abs(err_vessel_time) <= 0.15 else "FAIL"))
    print("        per segment (model / CFD median, s): " + ", ".join(
        "%s %.2f / %.2f" % (n_, by_name[n_].transit, vessel_stats[n_]["median_time_s"]) for n_ in vessel_names))
    print("CHECK 5 pipe lengths vs out/loop_paths.json: " + ", ".join(
        "%s %.3f / %.3f m" % (k_, v_["model_m"], v_["loop_paths_m"]) for k_, v_ in path_check.items())
          + " -> max error %.2f %%  [limit 1 %%] %s" % (100 * max_path_err, "PASS" if max_path_err <= 0.01 else "FAIL"))
    print("INFO SG primary volume: model %.1f m3 (2 water boxes + tubes) vs table %.1f m3"
          % (checks["sg_primary_volume"]["model_m3"], checks["sg_primary_volume"]["table_m3"]))

    result = {
        "loop_time_s": round(loop_time, 4), "mass_flow_loop_kg_s": M_LOOP,
        "segments": out_segments,
        "molecule": {"dt_s": dt, "samples": samples},
        "n16": {"half_life_s": half, "fraction_remaining": {k: round(float(v), 5) for k, v in n16.items()}},
        "checks": checks,
        "vessel_profile": vessel_profile(),
        "sources": {"vessel_lengths": "out/cfd/streamlines.json, median over the inlet_1 lines exiting through outlet_1 (%d lines)" % cfd_n_lines,
                    "pump_length": "out/loop_paths.json pump", "sg_tube_length": "mean_tube_length_above_tubesheet + 2 tubesheet_thickness"},
    }
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "loop1d.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
