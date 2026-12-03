"""Secondary circuit 1D model: heat balance, SG secondary side, turbines, MSR, condenser, return path.

`run_secondary()` returns the dictionary written to out/secondary1d.json. See secondary/README.md for the physics.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from secondary import turbine as tb  # noqa: E402
from secondary.lib1d import (G, GRAV, PL, Params, Profile, assemble, check, path_point, polyline_length, profile_from_time,  # noqa: E402
                             pt, ph, psat_pa, quality, sat, seg_length, time_checks, tsat_c, MOLECULE_COLUMNS, manhattan)

PR = Params(os.path.join(HERE, "params.json"))
N_PTS = 14  # samples per sub-part of the slow parts


def hJ(state):
    return state.h * 1e3


def hf_hg(p_pa):
    return sat(p_pa, 0).h * 1e3, sat(p_pa, 1).h * 1e3


def optional(key, default):
    try:
        return PL(key)
    except (KeyError, TypeError):
        return default


# ---------------------------------------------------------------------------------------------------------------- piecewise
def piecewise(parts, n_default=N_PTS):
    """Chain sub-parts (dict with L, t, T0, T1, p0, p1, x0, x1, optional n) into arrays s, t, T, p, x on s in 0..1."""
    total_l = sum(pp["L"] for pp in parts)
    s, t, T, p, x = [0.0], [0.0], [parts[0]["T0"]], [parts[0]["p0"]], [parts[0]["x0"]]
    l0, t0 = 0.0, 0.0
    for pp in parts:
        n = pp.get("n", n_default)
        f = np.linspace(0.0, 1.0, n + 1)[1:]
        shape = pp.get("shape")  # optional callable f -> f' for non linear T
        fq = shape(f) if shape else f
        s += list((l0 + f * pp["L"]) / total_l)
        t += list(t0 + f * pp["t"])
        T += list(pp["T0"] + fq * (pp["T1"] - pp["T0"]))
        p += list(pp["p0"] + f * (pp["p1"] - pp["p0"]))
        x += list(pp["x0"] + f * (pp["x1"] - pp["x0"]))
        l0 += pp["L"]
        t0 += pp["t"]
    return np.array(s), np.array(t), np.array(T), np.array(p), np.array(x)


def make_profile(name, label, length, source, followed, parts, n_default=N_PTS):
    s, t, T, p, x = piecewise(parts, n_default)
    s[-1] = 1.0
    return profile_from_time(name, label, length, source, followed, s, t, T, p, x)


# ---------------------------------------------------------------------------------------------------------------- heater schedule
def heater_schedule(n_lp, n_hp, t_cp_out, dt_fp, t_fw):
    """Feedwater outlet temperature of every heater (index 1..N from the condenser side); uses plant.json heater_outlet_temperatures_c."""
    n = n_lp + n_hp
    known = {}
    raw = optional("condensate_feedwater.heater_outlet_temperatures_c", {}) or {}
    for key, val in raw.items():
        if key.startswith("fwh"):
            try:
                known[int(key[3:])] = float(val)
            except ValueError:
                pass
    t_out = {}
    hp_known = sorted(i for i in known if n_lp < i <= n)
    if hp_known:
        i0 = hp_known[0]
        if len(hp_known) > 1:
            step = (known[hp_known[1]] - known[i0]) / (hp_known[1] - i0)
        else:
            step = 22.5
        for i in range(n_lp + 1, n + 1):
            t_out[i] = known.get(i, known[i0] + (i - i0) * step)
        t_in_hp = t_out[n_lp + 1] - step
        t_end_lp = t_in_hp - dt_fp
    else:
        step = (t_fw - t_cp_out - dt_fp) / n
        t_end_lp = t_cp_out + n_lp * step
        for i in range(n_lp + 1, n + 1):
            t_out[i] = t_end_lp + dt_fp + (i - n_lp) * step
    for i in range(1, n_lp + 1):
        t_out[i] = t_cp_out + (t_end_lp - t_cp_out) * i / n_lp
    return [t_out[i] for i in range(1, n + 1)]


# ---------------------------------------------------------------------------------------------------------------- SG
def tube_geometry():
    """z(s) of the representative U-tube (data/primary/loop_paths.json sg_tubes) and the heated part above the tubesheet."""
    with open(os.path.join(ROOT, "data", "primary", "loop_paths.json"), encoding="utf-8") as fh:
        pts = np.array(json.load(fh)["segments"]["sg_tubes"], float)
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    return pts, arc


def sg_model(m_sg, cr, p_dome, p_deck, h_fw, x_out, t_hot, t_cold):
    """Recirculation loop of one steam generator, 1D drift flux. Returns profiles on a z grid and key numbers."""
    pts, arc = tube_geometry()
    z_ts_top = G("steam_generator.tubesheet_bottom_z") + G("steam_generator.tubesheet_thickness")
    z_in = z_ts_top + PL("sg_secondary.wrapper_bottom_above_tubesheet")
    z_deck = PL("sg_secondary.separator_deck_z")
    z_level = PL("sg_secondary.normal_water_level_z")
    z_btop = z_ts_top + G("steam_generator.bundle_height_above_tubesheet")
    z_b0 = z_btop - G("steam_generator.ubend_radius_max")
    r_w = PL("sg_secondary.wrapper_inner_radius")
    a_tube = math.pi / 4 * G("steam_generator.tube_od") ** 2
    n_legs = 2 * G("steam_generator.tube_count")
    a_wrap = math.pi * r_w ** 2

    # --- axial distribution of the heat released by the tube: UA constant, secondary saturated, primary exponential
    t_sat_bundle = tsat_c(p_dome + 0.5 * (p_deck - p_dome))
    z = pts[:, 2]
    heated = z > z_ts_top + 1e-6
    seg_mid_z = 0.5 * (z[1:] + z[:-1])
    seg_heated = seg_mid_z > z_ts_top + 1e-6
    ds = np.diff(arc)
    s_heat = np.concatenate([[0.0], np.cumsum(ds * seg_heated)])
    ntu = math.log((t_hot - t_sat_bundle) / (t_cold - t_sat_bundle))
    frac_len = s_heat / s_heat[-1]
    t_prim = t_sat_bundle + (t_hot - t_sat_bundle) * np.exp(-ntu * frac_len)
    dq = (0.5 * (t_prim[1:] + t_prim[:-1]) - t_sat_bundle) * ds * seg_heated
    dq = dq / dq.sum()

    zg = np.linspace(z_in, z_deck, 300)
    phi = np.array([dq[seg_mid_z < zz].sum() for zz in zg])  # fraction of the heat released below zg (both legs)
    # flow area
    block = np.clip((z_btop - zg) / (z_btop - z_b0), 0.0, 1.0)
    area = a_wrap - n_legs * a_tube * block
    g_flux = cr * m_sg / area

    p_dc_at = lambda zz: p_dome + (p_deck - p_dome) + 0.0 * zz  # noqa: E731  (placeholder replaced below)
    st_l = sat(p_deck, 0)
    rho_f_ref = st_l.rho
    # downcomer pressure at height z: from the water level (dome pressure p_dome + dryers) down
    p_surface = p_deck  # water level sits under the separators: p at z_level is about p_deck
    p_dc = p_surface + rho_f_ref * GRAV * (z_level - zg)

    # --- inlet enthalpy: feedwater mixed with the recirculated saturated liquid
    h_f_dome = sat(p_deck, 0).h * 1e3
    h_in = (m_sg * h_fw + (cr * m_sg - m_sg) * h_f_dome) / (cr * m_sg)
    h_out_stream = sat(p_dome, 0).h * 1e3 + x_out * (sat(p_dome, 1).h - sat(p_dome, 0).h) * 1e3
    h_exit = (m_sg * h_out_stream + (cr - 1) * m_sg * h_f_dome) / (cr * m_sg)
    h_z = h_in + phi * (h_exit - h_in)

    c0, kgj = PR("sg.circulation_wrapper_c0"), PR("sg.drift_velocity_coeff")
    p_z = p_dc.copy()
    for _ in range(4):
        rho_m = np.empty_like(zg)
        x_z, alpha, u_g, u_f, t_z = (np.empty_like(zg) for _ in range(5))
        for k, zz in enumerate(zg):
            pp = p_z[k]
            sl, sv = sat(pp, 0), sat(pp, 1)
            hf, hg = sl.h * 1e3, sv.h * 1e3
            x = min(max((h_z[k] - hf) / (hg - hf), 0.0), 1.0)
            rf, rg = sl.rho, sv.rho
            sigma = sl.sigma
            if x <= 0:
                t_z[k] = ph(pp, h_z[k]).T - 273.15
                x_z[k], alpha[k], rho_m[k] = 0.0, 0.0, ph(pp, h_z[k]).rho
                u_f[k], u_g[k] = g_flux[k] / rho_m[k], g_flux[k] / rho_m[k]
                continue
            t_z[k] = sl.T - 273.15
            jg, jf = x * g_flux[k] / rg, (1 - x) * g_flux[k] / rf
            vgj = kgj * (sigma * GRAV * (rf - rg) / rf ** 2) ** 0.25
            ug = c0 * (jg + jf) + vgj
            a = jg / ug
            x_z[k], alpha[k] = x, a
            u_g[k], u_f[k] = ug, jf / (1 - a)
            rho_m[k] = a * rg + (1 - a) * rf
        # riser pressure: from the separator deck down, mixture hydrostatic head
        p_new = np.empty_like(zg)
        p_new[-1] = p_deck
        for k in range(len(zg) - 2, -1, -1):
            p_new[k] = p_new[k + 1] + 0.5 * (rho_m[k] + rho_m[k + 1]) * GRAV * (zg[k + 1] - zg[k])
        p_z = p_new
    z_sat = float(np.interp(0.0, x_z - 1e-9, zg)) if x_z[0] <= 0 else float(zg[0])
    idx_sat = np.argmax(x_z > 0) if np.any(x_z > 0) else len(zg) - 1
    return {
        "z": zg, "p": p_z, "t_c": t_z, "x": x_z, "alpha": alpha, "u_g": u_g, "u_f": u_f, "rho_m": rho_m, "g_flux": g_flux, "area": area,
        "h": h_z, "phi": phi, "z_in": z_in, "z_deck": z_deck, "z_ts_top": z_ts_top, "z_btop": z_btop, "z_level": z_level,
        "z_sat": float(zg[idx_sat]), "h_in": h_in, "h_exit": h_exit, "t_prim": t_prim, "ntu": ntu, "t_sat_bundle": t_sat_bundle,
        "x_exit": float(x_z[-1]), "alpha_exit": float(alpha[-1]), "tube_arc": arc, "tube_pts": pts, "dq": dq,
        "p_dc_bottom": float(p_dc[0]), "rho_f": rho_f_ref,
    }


# ---------------------------------------------------------------------------------------------------------------- main model
# ---------------------------------------------------------------------------------------------------------------- condenser shells
P_CW = 3.0e5  # Pa, pressure of the circulating water in the tubes (only used for its properties)
INHG_TO_PA = 3386.389


def cw_mass_flow():
    """Circulating water mass flow (kg/s) from the volume flow of plant.json."""
    return PL("circulating_water.flow") * pt(P_CW, PL("circulating_water.cold_temperature") + 8.0).rho


def cw_profile(q_shell):
    """Circulating water temperatures (C) at the inlet of shell 1 and at the outlet of each shell. The water crosses the shells in series
    (single pass, plant.json condenser.shell_count) and takes the duty q_shell[j] (W) in shell j."""
    m_cw = cw_mass_flow()
    t = [PL("circulating_water.cold_temperature")]
    for q in q_shell:
        h1 = pt(P_CW, t[-1]).h * 1e3 + q / m_cw
        t.append(brentq(lambda tt: pt(P_CW, tt).h * 1e3 - h1, t[-1], t[-1] + 40.0))
    return t


def shell_ntu_design(shell_p):
    """NTU of each shell (condensing steam, e-NTU: T_out = T_sat - (T_sat - T_in) exp(-NTU)) at the design point of the sources: the shell
    pressures of plant.json (Callaway Table 10.4-1 at 80 F water, Figure 10.1-3 of Wolf Creek) with the design duty split equally."""
    n = len(shell_p)
    t = cw_profile([PL("condenser.duty_w") / n] * n)
    return [math.log((tsat_c(shell_p[j]) - t[j]) / (tsat_c(shell_p[j]) - t[j + 1])) for j in range(n)]


def shell_pressures(q_shell, ntu):
    """Shell pressures (Pa) from the circulating water leaving each shell: T_sat = T_in + (T_out - T_in) / (1 - exp(-NTU)), i.e. the
    terminal temperature difference T_sat - T_out = (T_out - T_in) exp(-NTU) / (1 - exp(-NTU)) follows the duty of the shell."""
    t = cw_profile(q_shell)
    return [psat_pa(t[j] + (t[j + 1] - t[j]) / (1.0 - math.exp(-ntu[j]))) for j in range(len(q_shell))]


def run_secondary():
    """Cycle with the condenser coupled to the circulating water: each shell pressure follows the water leaving the shell (design NTU of the
    shell), each LP turbine exhausts into its own shell, and the duty of each shell follows from its exhaust. Fixed point iteration."""
    shell_p0 = [float(p) for p in optional("condenser.pressure_per_shell", [PL("condenser.pressure")] * int(PL("condenser.shell_count")))]
    ntu = shell_ntu_design(shell_p0)
    shell_p, history = list(shell_p0), []
    for _ in range(30):
        result = _run_secondary(shell_p)
        shell_new = shell_pressures(result["_internal"]["q_shell"], ntu)
        history.append(max(abs(a - b) for a, b in zip(shell_new, shell_p)))
        if history[-1] < 0.1:
            break
        shell_p = shell_new
    # the returned result was computed with shell_p, which differs from the pressures of the last water profile by history[-1] Pa
    result["assumptions"]["condenser_coupling"] = {
        "shell_pressure_source_pa": [round(p) for p in shell_p0], "shell_ntu": [round(v, 4) for v in ntu],
        "iterations": len(history), "last_change_pa": round(history[-1], 4),
        "note": "shell pressure = psat(T_in + (T_out - T_in) / (1 - exp(-NTU))) with the NTU of the design point; one LP turbine per shell"}
    result["checks"].append(check("condenser pressure coupling converged (shell pressure change below 0.1 Pa)", history[-1] < 0.1,
                                  f"{len(history)} iterations, last change {history[-1]:.3f} Pa"))
    return result


def _run_secondary(shell_p):
    # ---------------------------------------------------------------- constants and inputs
    n_sg = int(PL("main_steam.line_count"))
    p_nozzle = PL("sg_secondary.steam_pressure_outlet")
    carry = PL("sg_secondary.moisture_carryover")
    x_out = 1.0 - carry
    cr = PL("sg_secondary.circulation_ratio")
    t_fw = PL("sg_secondary.feedwater_temperature")
    m_bd_sg = PL("sg_secondary.blowdown_flow")  # kg/s per SG (plant.json table)
    q_core = G("core.thermal_power")
    rpm = PL("turbine.speed_rpm")
    n_lp_h, n_hp_h = int(PL("condensate_feedwater.lp_heater_stages")), int(PL("condensate_feedwater.hp_heater_stages"))
    n_h = n_lp_h + n_hp_h

    # primary pump heat
    rho_cold = pt(G("thermal_hydraulics.pressure"), G("thermal_hydraulics.t_cold")).rho
    q_rcp = n_sg * G("pump.rated_flow") * rho_cold * GRAV * G("pump.rated_head") / PR("primary_side.rcp_hydraulic_efficiency")
    l_primary = PR("primary_side.primary_heat_loss_mw") * 1e6
    q_sg_total = q_core + q_rcp - l_primary

    # condenser shells in series (pressures given by the caller, followed shell); one LP turbine exhausts into each shell
    shell_p = list(shell_p)
    n_shell = len(shell_p)
    if int(PL("turbine.lp.count")) != n_shell:
        raise ValueError("one LP turbine per condenser shell expected (WC-USAR 10.4.1.2.1)")
    k_shell = int(min(max(PR("condenser.followed_shell"), 1), n_shell))
    p_exh = float(shell_p[k_shell - 1])

    # ---------------------------------------------------------------- SG outlet, steam line (iterate on p_dome)
    p_hp_in = PL("turbine.hp.inlet_pressure")
    p_dome = p_nozzle * 1.004
    for _ in range(4):
        hf_n, hg_n = hf_hg(p_nozzle)
        h_s = hf_n + x_out * (hg_n - hf_n)
        p_fw_sg = p_dome + PR("sg.feed_pressure_over_dome_pa")
        h_fw = pt(p_fw_sg + 0.7e6, t_fw).h * 1e3  # feed pump discharge, then throttled to the SG feed pressure at constant enthalpy
        h_bd = sat(p_dome, 0).h * 1e3
        m_bd = n_sg * m_bd_sg
        m_s = (q_sg_total - m_bd * (h_bd - h_fw)) / (h_s - h_fw)  # total steam flow of the plant
        m_sg = m_s / n_sg
        st_n = ph(p_nozzle, h_s)
        rho_n = st_n.rho
        a_throat = PL("sg_secondary.flow_restrictor_throat_area")
        v_throat = m_sg / (sat(p_nozzle, 1).rho * a_throat)
        dp_restr = (1 - PR("sg.flow_restrictor_recovery")) * 0.5 * sat(p_nozzle, 1).rho * v_throat ** 2
        p_dome = p_nozzle + dp_restr
    p_sep_exit = p_dome + PR("sg.dryer_dp_pa")
    p_deck = p_sep_exit + PR("sg.separator_dp_pa")

    # main steam line friction (loop 1 line) and valves
    id_line = PL("main_steam.pipe_od") - 2 * PL("main_steam.pipe_wall")
    a_line = math.pi / 4 * id_line ** 2
    sg_x, sg_y = G("steam_generator.axis_x"), G("steam_generator.axis_y")
    msiv = PL("main_steam.msiv_point")
    entry = PL("site.connections.main_steam_entry")
    z_noz = G("steam_generator.top_z") - PR("steam_line.sg_nozzle_below_top_m")
    l_line_est = PR("steam_line.line_routing_factor") * manhattan([[sg_x, sg_y, z_noz], [sg_x, msiv[1], msiv[2]], msiv, entry])
    l_line, src_line = seg_length("nuclear", "main_steam_line", l_line_est)
    v_line = m_sg / (rho_n * a_line)
    dp_line = (PR("steam_line.friction_factor") * l_line / id_line + PR("steam_line.fittings_k")) * 0.5 * rho_n * v_line ** 2
    dp_tot_line_valves = p_nozzle - p_hp_in
    dp_line = min(dp_line, PR("steam_line.max_line_share_of_pressure_drop") * max(dp_tot_line_valves, 0.0))
    p_line_end = p_nozzle - dp_line

    # ---------------------------------------------------------------- turbine geometry
    n_hp_st = int(PL("turbine.hp.stages_per_flow"))
    n_lp_st = int(PL("turbine.lp.stages_per_flow"))
    hp_flows, lp_flows = int(PL("turbine.hp.flows")), int(PL("turbine.lp.count")) * int(PL("turbine.lp.flows_each"))
    d_hp = np.linspace(PL("turbine.hp.mean_diameter_first"), PL("turbine.hp.mean_diameter_last"), n_hp_st)
    h_hp = np.linspace(PL("turbine.hp.blade_height_first"), PL("turbine.hp.blade_height_last"), n_hp_st)
    h_lp0, h_lp1 = PL("turbine.lp.first_stage_blade_height"), PL("turbine.lp.last_stage_blade_length")
    h_lp = h_lp0 * (h_lp1 / h_lp0) ** (np.arange(n_lp_st) / max(n_lp_st - 1, 1))
    d_lp_last = PL("turbine.lp.last_stage_tip_diameter") - h_lp1
    d_lp = np.linspace(PL("turbine.lp.first_stage_mean_diameter"), d_lp_last, n_lp_st)

    def axial_lengths(casing_len, blades):
        avail = 0.5 * casing_len * (1 - PR("turbine.inlet_region_share"))
        w = PR("turbine.axial_weight_const") + PR("turbine.axial_weight_per_blade_height") * np.asarray(blades)
        return list(avail * w / w.sum()), 0.5 * casing_len * PR("turbine.inlet_region_share")

    ax_hp, inlet_hp = axial_lengths(PL("turbine.hp.casing_length"), h_hp)
    ax_lp, inlet_lp = axial_lengths(PL("turbine.lp.casing_length"), h_lp)

    # ---------------------------------------------------------------- thermodynamic chains (independent of the flows)
    h_hp_in = h_s  # throttling is isenthalpic
    chain_hp = tb.build_chain(p_hp_in, h_hp_in, PL("turbine.hp.exhaust_pressure"), d_hp, PR("turbine.efficiency_dry_hp"),
                              PR("turbine.baumann_alpha"), rpm)
    p_lp_in = PL("turbine.lp.inlet_pressure")
    st_lp_in = pt(p_lp_in, PL("turbine.lp.inlet_temperature"))
    h_lp_in_given = hJ(st_lp_in)
    # one LP chain per shell (own exhaust pressure); the chain of the followed shell is the one detailed in the stage table and the 3D turbine
    chains_lp = [tb.build_chain(p_lp_in, h_lp_in_given, p_j, d_lp, PR("turbine.efficiency_dry_lp"), PR("turbine.baumann_alpha"), rpm) for p_j in shell_p]
    chain_lp = chains_lp[k_shell - 1]
    p_hpe = chain_hp[-1]["p_out"]
    h_hpe, x_hpe = chain_hp[-1]["h_out"], chain_hp[-1]["x_out"]

    # ---------------------------------------------------------------- feedwater train temperatures and tap pressures
    h_hw = float(np.mean([hf_hg(p)[0] for p in shell_p]))
    t_hw = float(np.mean([tsat_c(p) for p in shell_p]))
    p_cp = PR("heaters.condensate_pump_discharge_pa")
    eta_p = PR("heaters.pump_efficiency")
    v_hw = sat(shell_p[0], 0).v
    h_cp_out = h_hw + v_hw * (p_cp - np.mean(shell_p)) / eta_p
    t_cp_out = ph(p_cp, h_cp_out).T - 273.15
    p_fp_out = p_fw_sg + 0.7e6
    p_fp_in = 0.9 * p_cp
    t_guess = 160.0
    dh_fp = pt(p_fp_in, t_guess).v * (p_fp_out - p_fp_in) / eta_p
    dt_fp = dh_fp / (pt(p_fp_in, t_guess).cp * 1e3)
    t_out = heater_schedule(n_lp_h, n_hp_h, t_cp_out, dt_fp, t_fw)
    t_in = []
    for i in range(n_h):
        if i == 0:
            t_in.append(t_cp_out)
        elif i == n_lp_h:
            t_in.append(t_out[i - 1] + dt_fp)
        else:
            t_in.append(t_out[i - 1])
    ttd, dca, dpf = (PR("heaters.terminal_temperature_difference_k"), PR("heaters.drain_cooler_approach_k"),
                     PR("heaters.extraction_line_dp_fraction"))
    p_tap, p_shell, ttd_actual, src_chain = [], [], [], []
    for i in range(n_h):
        hp_side = i >= n_lp_h
        lo = (PL("turbine.hp.exhaust_pressure") if hp_side else p_exh) * 1.02
        hi = (p_hp_in if hp_side else p_lp_in) * 0.98
        p_req = psat_pa(t_out[i] + ttd) / (1 - dpf)
        pt_i = min(max(p_req, lo), hi)
        if p_tap and pt_i < p_tap[-1] * 1.02:
            pt_i = p_tap[-1] * 1.02
        p_tap.append(pt_i)
        p_shell.append(pt_i * (1 - dpf))
        ttd_actual.append(tsat_c(pt_i * (1 - dpf)) - t_out[i])
    p_fw_lp, p_fw_hp = 0.95 * p_cp, p_fp_out
    p_fw_i = [p_fw_lp if i < n_lp_h else p_fw_hp for i in range(n_h)]
    h_in_i = [pt(p_fw_i[i], t_in[i]).h * 1e3 for i in range(n_h)]
    h_out_i = [pt(p_fw_i[i], t_out[i]).h * 1e3 for i in range(n_h)]
    t_drain = [t_in[i] + dca for i in range(n_h)]
    h_d = [pt(p_shell[i], t_drain[i]).h * 1e3 for i in range(n_h)]
    h_tap, tap_st = [], []
    for i in range(n_h):
        if i >= n_lp_h:
            h_i, st_i = tb.tap_state(chain_hp, p_tap[i])
        else:  # the three LP turbines feed the heater equally: mean steam enthalpy at the tap
            h_i = float(np.mean([tb.tap_state(ch, p_tap[i])[0] for ch in chains_lp]))
            st_i = ph(p_tap[i], h_i)
        h_tap.append(h_i)
        tap_st.append(st_i)

    # ---------------------------------------------------------------- MSR states
    dp_all = p_hpe - p_lp_in
    p_msr_in = p_hpe - PR("msr.dp_share_crossunder") * dp_all
    p_msr_out = p_msr_in - PR("msr.dp_share_msr") * dp_all
    p_rh1_out = p_msr_in - PR("msr.first_stage_reheater_pressure_drop_share") * (p_msr_in - p_msr_out)
    eps_sep = optional("msr.separator_efficiency", 0.97)
    x_s = x_hpe / (x_hpe + (1 - eps_sep) * (1 - x_hpe))
    hf_m, hg_m = hf_hg(p_msr_in)
    h_sepout = hf_m + x_s * (hg_m - hf_m)
    h_sep_liq = hf_m
    h_rh1 = pt(p_rh1_out, optional("msr.first_reheater_outlet_temperature", 215.0)).h * 1e3
    h_rh2 = pt(p_msr_out, PL("msr.outlet_temperature")).h * 1e3
    h_lp_in = min(h_lp_in_given, h_rh2)
    hf_l, hg_l = hf_hg(p_line_end)
    h_live = h_s  # live steam to the second reheater, same enthalpy as the HP inlet
    h_dr2 = sat(p_line_end * 0.97, 0).h * 1e3
    h_dr1 = sat(p_shell[-1], 0).h * 1e3
    # destinations of drains (0-based heater index)
    d_rh2 = n_h - 1
    d_rh1 = max(n_h - 2, 0)
    d_sep = max(n_lp_h - 1, 0)

    # ---------------------------------------------------------------- linear system for extraction flows
    nu = n_h + 2  # unknowns: extraction flows of the heaters, rh1 (first reheater steam), rh2 (live steam to second reheater)

    def vec(const=0.0, idx=None, coef=1.0):
        v = np.zeros(nu + 1)
        v[nu] = const
        if idx is not None:
            v[idx] = coef
        return v

    e = [vec(idx=i) for i in range(n_h)]
    rh1, rh2 = vec(idx=n_h), vec(idx=n_h + 1)
    m_fw = m_s + m_bd
    m_hp_in = vec(m_s) - rh2
    m_hpe = m_hp_in - rh1 - sum(e[i] for i in range(n_lp_h, n_h))
    m_w = eps_sep * (1 - x_hpe) * m_hpe
    m_vap = m_hpe - m_w
    m_exh = m_vap - sum(e[i] for i in range(n_lp_h))
    rows = []
    # reheater balances (steam side = water side)
    rows.append(m_vap * (h_rh1 - h_sepout) - rh1 * (h_tap[-1] - h_dr1))
    rows.append(m_vap * (h_rh2 - h_rh1) - rh2 * (h_live - h_dr2))
    f_next = vec()
    h_d_next = 0.0
    drains = [None] * n_h
    for i in range(n_h - 1, -1, -1):
        extra = vec()
        eq = vec(m_fw * (h_out_i[i] - h_in_i[i])) - e[i] * (h_tap[i] - h_d[i]) - f_next * (h_d_next - h_d[i])
        f_i = e[i] + f_next
        if i == d_rh2:
            eq = eq - rh2 * (h_dr2 - h_d[i])
            f_i = f_i + rh2
        if i == d_rh1:
            eq = eq - rh1 * (h_dr1 - h_d[i])
            f_i = f_i + rh1
        if i == d_sep:
            eq = eq - m_w * (h_sep_liq - h_d[i])
            f_i = f_i + m_w
        rows.append(eq)
        drains[i] = f_i
        f_next, h_d_next = f_i, h_d[i]
    a_mat = np.array([r[:nu] for r in rows])
    b_vec = -np.array([r[nu] for r in rows])
    sol = np.linalg.solve(a_mat, b_vec)

    def val(v):
        return float(v[:nu] @ sol + v[nu])

    e_val = [float(sol[i]) for i in range(n_h)]
    rh1_v, rh2_v = float(sol[n_h]), float(sol[n_h + 1])
    m_hp_v, m_hpe_v, m_w_v, m_vap_v, m_exh_v = (val(m_hp_in), val(m_hpe), val(m_w), val(m_vap), val(m_exh))
    f1 = val(drains[0])

    # ---------------------------------------------------------------- stages: kinematics (needs the flows)
    taps_hp = [(p_tap[i], e_val[i]) for i in range(n_lp_h, n_h)] + [(p_tap[-1], rh1_v)]
    taps_lp = [(p_tap[i], e_val[i]) for i in range(n_lp_h)]
    flows_hp = [(a / hp_flows, b / hp_flows) for a, b in tb.flows_per_stage(chain_hp, m_hp_v, taps_hp)]
    kin_args = dict(reaction=PR("turbine.reaction"), phi=PR("turbine.nozzle_velocity_coefficient"),
                    blockage=PR("turbine.annulus_blockage"), rpm=rpm)
    kin_hp = tb.kinematics(chain_hp, flows_hp, list(h_hp), ax_hp, **kin_args)
    w_hp = tb.stage_work(chain_hp, m_hp_v, taps_hp)
    # LP: each turbine (2 flows) takes 1/n of the steam and of every extraction and exhausts at the pressure of its own shell
    taps_lp_each = [(p_t, m_t / n_shell) for p_t, m_t in taps_lp]
    lp_each = []
    for j, ch in enumerate(chains_lp):
        flows_j = [(a / lp_flows, b / lp_flows) for a, b in tb.flows_per_stage(ch, m_vap_v, taps_lp)]
        kin_j = tb.kinematics(ch, flows_j, list(h_lp), ax_lp, **kin_args)
        c_j = kin_j[-1]["c_ax_out"]
        dh_loss_j = PR("turbine.exhaust_loss_factor") * 0.5 * c_j ** 2
        h_exh_j = ch[-1]["h_out"] + dh_loss_j
        st_j = ph(shell_p[j], h_exh_j)
        lp_each.append({"kin": kin_j, "c_exh": c_j, "w": tb.stage_work(ch, m_vap_v / n_shell, taps_lp_each), "w_loss": m_exh_v / n_shell * dh_loss_j,
                        "h_exh": h_exh_j, "st_exh": st_j, "x_exh": quality(st_j)})
    kin_lp = lp_each[k_shell - 1]["kin"]
    c_exh, h_exh, st_exh, x_exh = (lp_each[k_shell - 1][k] for k in ("c_exh", "h_exh", "st_exh", "x_exh"))  # followed shell
    w_lp = sum(e["w"] for e in lp_each)
    w_exh_loss = sum(e["w_loss"] for e in lp_each)
    w_shaft = w_hp + w_lp - w_exh_loss
    eta_m, eta_g = PR("turbine.mechanical_efficiency"), PR("turbine.generator_efficiency")
    p_gross = w_shaft * eta_m * eta_g
    l_gen_mech = w_shaft * (1 - eta_m * eta_g)

    # ---------------------------------------------------------------- condenser, pumps, closure
    # shell duty: its LP exhaust plus an equal share of the heater drains and the blowdown
    q_other = f1 * (h_d[0] - h_hw) + m_bd * (h_bd - h_hw)
    q_shell = [m_exh_v / n_shell * (e["h_exh"] - h_hw) + q_other / n_shell for e in lp_each]
    q_cond = sum(q_shell)
    t_cw = cw_profile(q_shell)
    t_sat_shell = [tsat_c(p_j) for p_j in shell_p]
    ttd_shell = [t_sat_shell[j] - t_cw[j + 1] for j in range(n_shell)]
    w_cp = m_fw * (h_cp_out - h_hw)
    h_fp_in = pt(p_fp_in, t_out[n_lp_h - 1]).h * 1e3
    h_fp_out = pt(p_fp_out, t_in[n_lp_h]).h * 1e3
    w_fp = m_fw * (h_fp_out - h_fp_in)
    h_final = pt(p_fp_out, t_out[-1]).h * 1e3
    h_to_sg = pt(p_fp_out, t_fw).h * 1e3
    l_feedline = max(m_fw * (h_final - h_to_sg), 0.0)
    l_cross = m_vap_v * (h_rh2 - h_lp_in)
    # SG energy with the actual feedwater enthalpy (SG sees h_to_sg when the line cools; same value when no loss)
    e_in = q_core + q_rcp + w_cp + w_fp
    e_out = p_gross + q_cond + l_gen_mech + l_primary + l_feedline + l_cross
    sg_energy = m_s * (h_s - h_fw) + m_bd * (h_bd - h_fw)
    mass_closure = abs(m_exh_v + f1 + m_bd - m_fw) / m_fw
    ratio_cond = m_exh_v / (m_s + m_bd)
    cond_shell_flow = m_exh_v / n_shell

    # ---------------------------------------------------------------- SG secondary profile
    t_hot, t_cold = G("thermal_hydraulics.t_hot"), G("thermal_hydraulics.t_cold")
    sg = sg_model(m_sg, cr, p_dome, p_deck, h_fw, x_out, t_hot, t_cold)
    # handoff_1: 30 % of the arclength of sg_tubes (hot side, going up)
    pts, arc = sg["tube_pts"], sg["tube_arc"]
    i30 = int(np.searchsorted(arc, 0.3 * arc[-1]))
    z_m2_loop = float(pts[i30, 2])
    m2_point = path_point("nuclear", "m2_start")
    z_m2 = float(m2_point[2]) if m2_point else z_m2_loop
    z_m2 = min(max(z_m2, sg["z_in"] + 0.05), sg["z_deck"] - 0.5)
    zg = sg["z"]

    def at(arr, z0):
        return float(np.interp(z0, zg, arr))

    profiles = []
    # ---- 0 sg_bundle: vapor from m2_start up to the separator deck
    kmask = zg >= z_m2
    zz = np.concatenate([[z_m2], zg[kmask]])
    ug = np.concatenate([[at(sg["u_g"], z_m2)], sg["u_g"][kmask]])
    xs_ = np.concatenate([[at(sg["x"], z_m2)], sg["x"][kmask]])
    ps_ = np.concatenate([[at(sg["p"], z_m2)], sg["p"][kmask]])
    ts_ = np.concatenate([[at(sg["t_c"], z_m2)], sg["t_c"][kmask]])
    ug = np.maximum(ug, 0.05)
    dz = np.diff(zz)
    tcum = np.concatenate([[0.0], np.cumsum(dz / (0.5 * (ug[1:] + ug[:-1])))])
    rise = zz[-1] - zz[0]
    l_b_est = rise * PR("sg.bundle_zigzag_factor")
    l_b, src_b = seg_length("nuclear", "sg_bundle", l_b_est)
    sfrac = (zz - zz[0]) / rise
    profiles.append(profile_from_time("sg_bundle", "faisceau tubulaire", l_b, src_b, True, sfrac, tcum, ts_, ps_, xs_))

    # ---- 1 sg_separators
    rho_g_dome = sat(p_sep_exit, 1).rho
    n_sep, d_sep_ = int(PL("sg_secondary.primary_separator_count")), PL("sg_secondary.primary_separator_diameter")
    h_sep = PL("sg_secondary.primary_separator_height")
    a_sep = n_sep * math.pi / 4 * d_sep_ ** 2 * PR("sg.separator_free_area_fraction")
    v_ax_sep = m_sg / (rho_g_dome * a_sep)
    r_up = G("steam_generator.upper_shell_outer_radius") - PR("sg.upper_shell_wall_m")
    a_up = math.pi * r_up ** 2
    v_dome = m_sg / (rho_g_dome * a_up)
    z_dry0, z_dry1 = PL("sg_secondary.dryer_z0"), PL("sg_secondary.dryer_z1")
    l_plen = max(z_dry0 - (sg["z_deck"] + h_sep), 0.0)
    l_sep_est = h_sep * PR("sg.separator_path_factor") + l_plen
    l_sep, src_sep = seg_length("nuclear", "sg_separators", l_sep_est)
    x_sep_out = PR("sg.separator_exit_quality")
    t_sat_sep = tsat_c(p_sep_exit)
    parts = [
        {"L": l_sep_est - l_plen, "t": h_sep / v_ax_sep, "T0": sg["t_c"][-1], "T1": t_sat_sep, "p0": p_deck, "p1": p_sep_exit + 0.1 * (p_deck - p_sep_exit),
         "x0": sg["x_exit"], "x1": x_sep_out, "n": 14},
        {"L": max(l_plen, 1e-3), "t": l_plen / v_dome if l_plen > 0 else 1e-3, "T0": t_sat_sep, "T1": t_sat_sep, "p0": p_sep_exit + 0.1 * (p_deck - p_sep_exit),
         "p1": p_sep_exit, "x0": x_sep_out, "x1": x_sep_out, "n": 6},
    ]
    profiles.append(make_profile("sg_separators", "séparateurs", l_sep, src_sep, True, parts))

    # ---- 2 sg_dryers
    a_dry = a_up * PR("sg.dryer_vane_open_fraction")
    v_vane = m_sg / (rho_g_dome * a_dry)
    l_dry_est = (z_dry1 - z_dry0) * PR("sg.dryer_path_factor")
    l_dry, src_dry = seg_length("nuclear", "sg_dryers", l_dry_est)
    t_dry = l_dry_est / v_vane
    parts = [{"L": l_dry_est, "t": t_dry, "T0": t_sat_sep, "T1": tsat_c(p_dome), "p0": p_sep_exit, "p1": p_dome, "x0": x_sep_out, "x1": x_out, "n": 14}]
    profiles.append(make_profile("sg_dryers", "sécheurs", l_dry, src_dry, True, parts))

    # ---- 3 sg_steam_outlet: dome, then nozzle with flow restrictor (venturi)
    l_out_est = PR("sg.dome_path_length_m")
    l_out, src_out = seg_length("nuclear", "sg_steam_outlet", l_out_est)
    rho_g_n = sat(p_nozzle, 1).rho
    a_noz = math.pi / 4 * PL("sg_secondary.steam_outlet_nozzle_id") ** 2
    v_noz = m_sg / (rho_g_n * a_noz)
    frac_dome, frac_conv, frac_throat = 0.62, 0.20, 0.06
    seg_sp = [(0.0, v_dome), (frac_dome, v_dome * 1.6), (frac_dome + frac_conv, v_throat * 0.9), (frac_dome + frac_conv + frac_throat, v_throat),
              (1.0, v_noz)]
    s_o = np.linspace(0, 1, 60)
    v_o = np.exp(np.interp(s_o, [a for a, _ in seg_sp], [math.log(b) for _, b in seg_sp]))
    inv = l_out_est / v_o
    t_o = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(s_o))])
    p_o = np.interp(s_o, [0, frac_dome + frac_conv, frac_dome + frac_conv + frac_throat, 1.0], [p_dome, p_dome, p_dome - 0.5 * rho_g_n * v_throat ** 2 * 0.98 + 0.5 * rho_g_n * v_noz ** 2 * 0.0, p_nozzle])
    p_o = np.maximum(p_o, 0.9 * p_nozzle)
    t_o_c = np.array([tsat_c(pp) for pp in p_o])
    profiles.append(profile_from_time("sg_steam_outlet", "sortie vapeur", l_out, src_out, True, s_o, t_o, t_o_c, p_o, np.full_like(s_o, x_out)))

    # ---- 4 main_steam_line
    s_l = np.linspace(0, 1, 40)
    p_l = p_nozzle - s_l * dp_line
    rho_l = np.array([ph(pp, h_s).rho for pp in p_l])
    t_l = np.array([ph(pp, h_s).T - 273.15 for pp in p_l])
    x_l = np.array([quality(ph(pp, h_s)) for pp in p_l])
    v_l = m_sg / (rho_l * a_line)
    profiles.append(_from_speed("main_steam_line", "ligne vapeur principale", l_line, src_line, True, s_l, v_l, t_l, p_l, x_l))

    # ---- 5 steam_valves
    st_hpin = ph(p_hp_in, h_s)
    l_valve_est = manhattan([entry, [PL("site.turbine_building.center_xy")[0] + PL("turbine.train_center_s")["hp"],
                                     PL("site.turbine_building.center_xy")[1],
                                     PL("site.grade_z") + PL("site.turbine_building.shaft_above_grade") + PL("turbine.hp.casing_outer_radius")]]) \
        + PR("steam_line.valve_extra_path_m")
    l_valve, src_valve = seg_length("turbine", "steam_valves", l_valve_est)
    s_v = np.linspace(0, 1, 50)
    v_pipe_in = m_sg / (ph(p_line_end, h_s).rho * a_line)
    v_valve_throat = m_sg / (st_hpin.rho * PR("steam_line.valve_throat_area_m2"))
    v_pipe_out = m_sg / (st_hpin.rho * a_line)
    v_v = np.exp(np.interp(s_v, [0, 0.8, 0.88, 0.94, 1.0], [math.log(v_pipe_in), math.log(v_pipe_in), math.log(v_valve_throat),
                                                           math.log(v_pipe_out), math.log(v_pipe_out)]))
    p_v = np.interp(s_v, [0, 0.8, 0.9, 1.0], [p_line_end, p_line_end, p_hp_in, p_hp_in])
    t_v = np.array([ph(pp, h_s).T - 273.15 for pp in p_v])
    x_v = np.array([quality(ph(pp, h_s)) for pp in p_v])
    profiles.append(_from_speed("steam_valves", "vannes d'admission", l_valve, src_valve, True, s_v, v_v, t_v, p_v, x_v))

    # ---- 6 hp_turbine, 10 lp_turbine
    def turbine_profile(name, label, kin, inlet_len, casing_flow_state, followed=True):
        parts_, total_path = [], 0.0
        c1 = kin[0]
        t_start = kin[0]["t_in_c"]
        parts_.append({"L": inlet_len, "t": inlet_len / c1["c_ax"], "T0": t_start, "T1": t_start, "p0": kin[0]["p_in"], "p1": kin[0]["p_in"],
                       "x0": kin[0]["x_in"], "x1": kin[0]["x_in"], "n": 4})
        for st in kin:
            p_mid = math.sqrt(st["p_in"] * st["p_out"])
            h_mid = st["h_in"] - (1 - 0.5) * (st["h_in"] - st["h_out"])
            st_mid = ph(p_mid, h_mid)
            states = [(st["p_in"], st["t_in_c"], st["x_in"]), (p_mid, st_mid.T - 273.15, quality(st_mid)), (st["p_out"], st["t_out_c"], st["x_out"])]
            for r, row in enumerate(st["rows"]):
                a_, b_ = states[r], states[r + 1]
                parts_.append({"L": row["path_m"], "t": row["time_s"], "T0": a_[1], "T1": b_[1], "p0": a_[0], "p1": b_[0], "x0": a_[2], "x1": b_[2], "n": 8})
        l_mine = sum(pp["L"] for pp in parts_)
        length, src = seg_length("turbine", name, l_mine)
        return make_profile(name, label, length, src, followed, parts_), l_mine

    prof_hp, l_hp_path = turbine_profile("hp_turbine", "turbine haute pression", kin_hp, inlet_hp, None)
    profiles.append(prof_hp)

    # ---- 7 crossunder
    n_msr = int(PL("msr.count"))
    id_cu = PR("msr.crossunder_id_m")
    l_cu, src_cu = seg_length("turbine", "crossunder", PR("msr.crossunder_length_m"))
    st_hpe = ph(p_hpe, h_hpe)
    v_cu = m_hpe_v / n_msr / (st_hpe.rho * math.pi / 4 * id_cu ** 2)
    s_c = np.linspace(0, 1, 20)
    p_c = p_hpe + s_c * (p_msr_in - p_hpe)
    t_c = np.array([tsat_c(pp) for pp in p_c])
    profiles.append(_from_speed("crossunder", "vers les sécheurs-surchauffeurs", l_cu, src_cu, True, s_c, np.full_like(s_c, v_cu), t_c, p_c,
                                np.full_like(s_c, x_hpe)))

    # ---- 8 msr
    v_msr_shell = math.pi / 4 * PL("msr.diameter") ** 2 * PL("msr.length")
    v_free = v_msr_shell * PR("msr.free_volume_fraction")
    rho_sep = ph(p_msr_in, h_sepout).rho
    rho_rh1 = ph(p_rh1_out, h_rh1).rho
    rho_rh2 = ph(p_msr_out, h_rh2).rho
    shares = [0.25, 0.30, 0.45]  # separator, first reheater, second reheater share of the free volume
    vols = [v_free * s for s in shares]
    rho_in_msr = ph(p_msr_in, h_hpe).rho
    t_parts = [vols[0] * 0.5 * (rho_in_msr + rho_sep) / (0.5 * (m_hpe_v + m_vap_v) / n_msr),
               vols[1] * 0.5 * (rho_sep + rho_rh1) / (m_vap_v / n_msr),
               vols[2] * 0.5 * (rho_rh1 + rho_rh2) / (m_vap_v / n_msr)]
    l_msr, src_msr = seg_length("turbine", "msr", PR("msr.path_length_m"))
    l_msr_est = PR("msr.path_length_m")
    p_a, p_b = p_msr_in, p_rh1_out
    t_sat_in = tsat_c(p_msr_in)
    parts = [
        {"L": l_msr_est * shares[0], "t": t_parts[0], "T0": t_sat_in, "T1": t_sat_in, "p0": p_msr_in, "p1": p_msr_in - 0.1 * (p_msr_in - p_msr_out),
         "x0": x_hpe, "x1": x_s, "n": 10},
        {"L": l_msr_est * shares[1], "t": t_parts[1], "T0": t_sat_in, "T1": ph(p_rh1_out, h_rh1).T - 273.15, "p0": p_msr_in - 0.1 * (p_msr_in - p_msr_out),
         "p1": p_rh1_out, "x0": x_s, "x1": 1.0, "n": 10},
        {"L": l_msr_est * shares[2], "t": t_parts[2], "T0": ph(p_rh1_out, h_rh1).T - 273.15, "T1": ph(p_msr_out, h_rh2).T - 273.15, "p0": p_rh1_out,
         "p1": p_msr_out, "x0": 1.0, "x1": 1.0, "n": 10},
    ]
    profiles.append(make_profile("msr", "sécheur-surchauffeur", l_msr, src_msr, True, parts))

    # ---- 9 crossover
    id_co = PR("msr.crossover_id_m")
    l_co, src_co = seg_length("turbine", "crossover", PR("msr.crossover_length_m"))
    st_lpin = ph(p_lp_in, h_lp_in)
    v_co = m_vap_v / lp_flows / (st_lpin.rho * math.pi / 4 * id_co ** 2)
    s_c = np.linspace(0, 1, 20)
    p_c = p_msr_out + s_c * (p_lp_in - p_msr_out)
    t_c = np.interp(s_c, [0, 1], [ph(p_msr_out, h_rh2).T - 273.15, st_lpin.T - 273.15])
    profiles.append(_from_speed("crossover", "vers les turbines basse pression", l_co, src_co, True, s_c, np.full_like(s_c, v_co), t_c, p_c,
                                np.ones_like(s_c)))

    prof_lp, l_lp_path = turbine_profile("lp_turbine", "turbine basse pression", kin_lp, inlet_lp, None)
    profiles.append(prof_lp)

    # ---- 11 condenser_shell
    st_sh = ph(p_exh, h_exh)
    q_vol_shell = (m_exh_v / n_shell) / st_sh.rho
    a_neck = PL("turbine.lp.casing_width") * PL("turbine.lp.casing_length")
    a_bundle = PL("condenser.shell_width") * PL("condenser.tube_length") * PR("condenser.bundle_open_fraction")
    v_neck, v_bund = q_vol_shell / a_neck, q_vol_shell / a_bundle
    l_cs, src_cs = seg_length("turbine", "condenser_shell", PR("condenser.neck_path_length_m"))
    s_c = np.linspace(0, 1, 30)
    v_c = np.exp(np.interp(s_c, [0, 0.5, 1.0], [math.log(v_neck), math.log(0.5 * (v_neck + v_bund)), math.log(v_bund)]))
    p_c = np.interp(s_c, [0, 1], [p_exh, p_exh * 0.985])
    profiles.append(_from_speed("condenser_shell", "condenseur", l_cs, src_cs, True, s_c, v_c, np.array([tsat_c(pp) for pp in p_c]), p_c,
                                np.full_like(s_c, x_exh)))

    # ---------------------------------------------------------------- return path (not followed)
    rho_l = lambda p_, t_: pt(p_, t_).rho  # noqa: E731
    q_fw = m_fw  # kg/s
    # 12 hotwell
    v_hw_water = PL("condenser.hotwell_volume_per_shell") * PR("condenser.hotwell_water_fraction")
    rho_hw = sat(p_exh, 0).rho
    t_hotwell = v_hw_water * rho_hw / (q_fw / n_shell)
    l_hw, src_hw = seg_length("turbine", "hotwell", PR("condenser.hotwell_path_length_m"))
    t_sh = tsat_c(p_exh)
    parts = [{"L": l_hw, "t": t_hotwell, "T0": t_sh, "T1": t_sh, "p0": p_exh, "p1": p_exh + rho_hw * GRAV * 1.0, "x0": 0.0, "x1": 0.0, "n": 10}]
    profiles.append(make_profile("hotwell", "puits du condenseur", l_hw, src_hw, False, parts))

    # 13 condensate_line: header, pumps, LP heaters (strings in parallel)
    id_h = PL("condensate_feedwater.condensate_header_id")
    n_cp = int(PL("condensate_feedwater.condensate_pump_count"))
    n_lp_str = int(optional("condensate_feedwater.lp_heater_strings", PL("condensate_feedwater.heater_strings")))
    l_pipe = PR("return_path.condensate_pipe_length_m")
    l_pump_c = 5.0
    l_lp_h = PR("return_path.lp_heater_path_length_m")
    v_pipe_c = math.pi / 4 * id_h ** 2 * l_pipe
    rho_c = rho_l(p_cp, t_cp_out)
    parts = [{"L": l_pipe, "t": v_pipe_c * rho_c / q_fw, "T0": t_hw, "T1": t_hw, "p0": mean_p(shell_p), "p1": mean_p(shell_p) + 3e4, "x0": 0.0, "x1": 0.0, "n": 12},
             {"L": l_pump_c, "t": PR("return_path.condensate_pump_volume_m3") * rho_c / (q_fw / n_cp), "T0": t_hw, "T1": t_cp_out, "p0": mean_p(shell_p) + 3e4,
              "p1": p_cp, "x0": 0.0, "x1": 0.0, "n": 6}]
    for i in range(n_lp_h):
        parts.append({"L": l_lp_h, "t": PR("return_path.lp_heater_tube_volume_m3") * rho_l(p_fw_i[i], 0.5 * (t_in[i] + t_out[i])) / (q_fw / n_lp_str),
                      "T0": t_in[i], "T1": t_out[i], "p0": p_cp * (1 - 0.01 * i), "p1": p_cp * (1 - 0.01 * (i + 1)), "x0": 0.0, "x1": 0.0, "n": 8})
    l_cl_est = sum(pp["L"] for pp in parts)
    l_cl, src_cl = seg_length("turbine", "condensate_line", l_cl_est)
    profiles.append(make_profile("condensate_line", "pompes d'extraction et réchauffeurs basse pression", l_cl, src_cl, False, parts))

    # 14 feedwater_pumps
    n_fp = int(PL("condensate_feedwater.feedwater_pump_count"))
    rho_fp = rho_l(p_fp_in, t_out[n_lp_h - 1])
    parts = [{"L": 4.0, "t": PR("return_path.feedwater_pipe_header_volume_m3") * rho_fp / q_fw, "T0": t_out[n_lp_h - 1], "T1": t_out[n_lp_h - 1],
              "p0": p_fp_in, "p1": p_fp_in, "x0": 0.0, "x1": 0.0, "n": 6},
             {"L": PR("return_path.feedwater_pump_path_length_m") - 4.0, "t": PR("return_path.feedwater_pump_volume_m3") * rho_fp / (q_fw / n_fp),
              "T0": t_out[n_lp_h - 1], "T1": t_in[n_lp_h], "p0": p_fp_in, "p1": p_fp_out, "x0": 0.0, "x1": 0.0, "n": 8}]
    l_fp, src_fp = seg_length("turbine", "feedwater_pumps", PR("return_path.feedwater_pump_path_length_m"))
    profiles.append(make_profile("feedwater_pumps", "pompes alimentaires", l_fp, src_fp, False, parts))

    # 15 hp_heaters
    n_hp_str = int(PL("condensate_feedwater.heater_strings"))
    l_hp_h = PR("return_path.hp_heater_path_length_m")
    parts = []
    for i in range(n_lp_h, n_h):
        parts.append({"L": l_hp_h, "t": PR("return_path.hp_heater_tube_volume_m3") * rho_l(p_fp_out, 0.5 * (t_in[i] + t_out[i])) / (q_fw / n_hp_str),
                      "T0": t_in[i], "T1": t_out[i], "p0": p_fp_out * (1 - 0.005 * (i - n_lp_h)), "p1": p_fp_out * (1 - 0.005 * (i - n_lp_h + 1)),
                      "x0": 0.0, "x1": 0.0, "n": 8})
    l_hh, src_hh = seg_length("turbine", "hp_heaters", sum(pp["L"] for pp in parts))
    profiles.append(make_profile("hp_heaters", "réchauffeurs haute pression", l_hh, src_hh, False, parts))

    # 16 feedwater_line (one line per SG), 17 sg_feedwater
    id_fw = PL("condensate_feedwater.feedwater_line_id")
    a_fw = math.pi / 4 * id_fw ** 2
    p_a_fw = p_fp_out * (1 - 0.005 * n_hp_h)
    p_exit_fw = p_fw_sg + 0.3e6
    rho_fw = rho_l(p_a_fw, t_fw)
    l_fl, src_fl = seg_length("turbine", "feedwater_line", PR("return_path.feedwater_line_length_m"))
    v_fw = (q_fw / n_sg) / (rho_fw * a_fw)
    parts = [{"L": l_fl, "t": l_fl / v_fw, "T0": t_out[-1], "T1": t_fw, "p0": p_a_fw, "p1": p_exit_fw, "x0": 0.0, "x1": 0.0, "n": 20}]
    profiles.append(make_profile("feedwater_line", "ligne d'eau alimentaire", l_fl, src_fl, False, parts))

    fw_exit = PL("site.connections.feedwater_exit")
    fr_z = PL("sg_secondary.feedring_z")
    l_sgfw_est = PR("return_path.sg_feedwater_routing_factor") * manhattan([fw_exit, [sg_x, sg_y, fr_z]]) + PR("return_path.feedring_path_m")
    l_sgfw, src_sgfw = seg_length("nuclear", "sg_feedwater", l_sgfw_est)
    id_nz = PL("sg_secondary.feedwater_nozzle_id")
    v_sgfw = (q_fw / n_sg) / (rho_fw * math.pi / 4 * id_nz ** 2)
    v_ring = (q_fw / n_sg) / (rho_fw * math.pi / 4 * PL("sg_secondary.feedring_pipe_id") ** 2 * 2)  # two ring branches
    t_main = (l_sgfw_est - PR("return_path.feedring_path_m")) / v_sgfw
    parts = [{"L": l_sgfw_est - PR("return_path.feedring_path_m"), "t": t_main, "T0": t_fw, "T1": t_fw, "p0": p_exit_fw, "p1": p_fw_sg, "x0": 0.0, "x1": 0.0, "n": 14},
             {"L": PR("return_path.feedring_path_m"), "t": PR("return_path.feedring_path_m") / v_ring, "T0": t_fw, "T1": t_fw, "p0": p_fw_sg,
              "p1": p_fw_sg - 0.05e6, "x0": 0.0, "x1": 0.0, "n": 6}]
    profiles.append(make_profile("sg_feedwater", "arrivée d'eau alimentaire", l_sgfw, src_sgfw, False, parts))

    # 18 sg_downcomer: feedring down the annulus, under the wrapper, back up the bundle to m2_start
    r_in_shell = G("steam_generator.lower_shell_outer_radius") - PL("sg_secondary.lower_shell_thickness")
    r_wrap_out = PL("sg_secondary.wrapper_inner_radius") + PL("sg_secondary.wrapper_thickness")
    a_dc = math.pi * (r_in_shell ** 2 - r_wrap_out ** 2)
    m_rec = cr * m_sg
    rho_dc = sg["rho_f"]
    v_dc = m_rec / (rho_dc * a_dc)
    z_fr, z_low = fr_z, sg["z_in"]
    l_down = z_fr - z_low
    l_circ = PR("return_path.downcomer_circumferential_m")
    kmask2 = zg <= z_m2
    zu = np.concatenate([zg[kmask2], [z_m2]])
    uf = np.concatenate([sg["u_f"][kmask2], [at(sg["u_f"], z_m2)]])
    t_up = np.concatenate([sg["t_c"][kmask2], [at(sg["t_c"], z_m2)]])
    x_up = np.concatenate([sg["x"][kmask2], [at(sg["x"], z_m2)]])
    p_up = np.concatenate([sg["p"][kmask2], [at(sg["p"], z_m2)]])
    uf = np.maximum(uf, 0.05)
    t_bundle = float(np.sum(np.diff(zu) / (0.5 * (uf[1:] + uf[:-1]))))
    l_up = (z_m2 - z_low) * PR("sg.bundle_zigzag_factor")
    l_dc_est = l_down + l_circ + l_up
    l_dc, src_dc = seg_length("nuclear", "sg_downcomer", l_dc_est)
    t_mix = float(sg["h_in"])
    t_mixed_c = ph(p_deck + rho_dc * GRAV * (sg["z_level"] - z_low), sg["h_in"]).T - 273.15
    mix_len = PR("sg.feedring_mixing_fraction") * l_down
    p_bot = p_deck + rho_dc * GRAV * (sg["z_level"] - z_low)
    parts = [{"L": mix_len, "t": mix_len / v_dc, "T0": t_fw, "T1": t_mixed_c, "p0": p_deck + rho_dc * GRAV * (sg["z_level"] - z_fr), "p1": p_deck + rho_dc * GRAV * (sg["z_level"] - z_fr + mix_len),
              "x0": 0.0, "x1": 0.0, "n": 14, "shape": lambda f: 1 - (1 - f) ** 2},
             {"L": l_down - mix_len + l_circ, "t": (l_down - mix_len + l_circ) / v_dc, "T0": t_mixed_c, "T1": t_mixed_c,
              "p0": p_deck + rho_dc * GRAV * (sg["z_level"] - z_fr + mix_len), "p1": p_bot, "x0": 0.0, "x1": 0.0, "n": 14},
             {"L": l_up, "t": t_bundle, "T0": t_mixed_c, "T1": float(t_up[-1]), "p0": p_bot, "p1": float(p_up[-1]), "x0": 0.0, "x1": float(x_up[-1]), "n": 30}]
    prof_dc = make_profile("sg_downcomer", "descente annulaire", l_dc, src_dc, False, parts)
    # replace the linear bundle part by the actual T(z) profile
    nb = 30
    idx_b = slice(len(prof_dc.s) - nb, len(prof_dc.s))
    zb = np.interp(np.linspace(0, 1, nb), [0, 1], [z_low, z_m2])
    prof_dc.temp[idx_b] = np.interp(zb, zu, t_up)
    prof_dc.x[idx_b] = np.interp(zb, zu, x_up)
    prof_dc.p[idx_b] = np.interp(zb, zu, p_up)
    profiles.append(prof_dc)
    prof_dc.temp[-1] = prof_dc.temp[-1]

    # recompute the speed arrays of profiles built from parts: done in profile_from_time
    segments, samples, t_end = assemble(profiles)
    followed_flags = [True] * 12 + [False] * 7
    for sgm, fl in zip(segments, followed_flags):
        sgm["followed"] = fl
    # ---------------------------------------------------------------- headline, cycle, stages
    stage_rows = []
    for name, kin in (("hp", kin_hp), ("lp", kin_lp)):
        for i, st in enumerate(kin):
            stage_rows.append({
                "turbine": name, "stage": i + 1, "p_in_pa": round(st["p_in"]), "p_out_pa": round(st["p_out"]),
                "t_in_c": round(st["t_in_c"], 2), "t_out_c": round(st["t_out_c"], 2), "quality": round(st["x_out"], 4), "quality_in": round(st["x_in"], 4),
                "mean_radius_m": round(st["d_mean"] / 2, 4), "blade_height_m": round(st["blade_h"], 4), "axial_length_m": round(st["axial_len"], 4),
                "abs_velocity_ms": round(st["c1"], 1), "axial_velocity_ms": round(st["c_ax"], 1), "exit_abs_velocity_ms": round(st["c2"], 1),
                "blade_speed_ms": round(st["u_blade"], 1), "swirl_angle_deg": round(st["swirl_deg"], 1), "enthalpy_drop_kj_kg": round(st["dh"] / 1e3, 2),
                "isentropic_efficiency": round(st["eta"], 4), "transit_time_s": round(st["transit_s"], 6), "path_length_m": round(st["path_m"], 4),
                "stator_time_s": round(st["rows"][0]["time_s"], 6), "rotor_time_s": round(st["rows"][1]["time_s"], 6),
                "mass_flow_per_flow_path_kg_s": round(st["m_flow"], 2),
            })

    seg_by = {s["name"]: s for s in segments}
    t_hp_total = seg_by["hp_turbine"]["t_exit_s"] - seg_by["hp_turbine"]["t_enter_s"]
    t_lp_total = seg_by["lp_turbine"]["t_exit_s"] - seg_by["lp_turbine"]["t_enter_s"]
    t_followed = segments[11]["t_exit_s"]
    sg_res = PL("sg_secondary.water_mass_full_power") / m_sg
    inv_model = sum(sgm["t_exit_s"] - sgm["t_enter_s"] for sgm in segments[12:18]) * m_fw + n_sg * PL("sg_secondary.water_mass_full_power")
    heaters = []
    for i in range(n_h):
        heaters.append({"heater": i + 1, "side": "hp" if i >= n_lp_h else "lp", "t_in_c": round(t_in[i], 2), "t_out_c": round(t_out[i], 2),
                        "p_tap_pa": round(p_tap[i]), "p_shell_pa": round(p_shell[i]), "ttd_k": round(ttd_actual[i], 2),
                        "extraction_kg_s": round(e_val[i], 2), "drain_kg_s": round(val(drains[i]), 2)})
    cycle = {
        "state_points": {
            "sg_outlet": {"p_pa": round(p_nozzle), "t_c": round(st_n.T - 273.15, 2), "h_kj_kg": round(h_s / 1e3, 1), "x": round(x_out, 4)},
            "hp_inlet": {"p_pa": round(p_hp_in), "t_c": round(st_hpin.T - 273.15, 2), "h_kj_kg": round(h_s / 1e3, 1), "x": round(quality(st_hpin), 4)},
            "hp_exhaust": {"p_pa": round(p_hpe), "t_c": round(st_hpe.T - 273.15, 2), "h_kj_kg": round(h_hpe / 1e3, 1), "x": round(x_hpe, 4)},
            "after_separator": {"p_pa": round(p_msr_in), "t_c": round(tsat_c(p_msr_in), 2), "h_kj_kg": round(h_sepout / 1e3, 1), "x": round(x_s, 4)},
            "after_first_reheater": {"p_pa": round(p_rh1_out), "t_c": round(ph(p_rh1_out, h_rh1).T - 273.15, 2), "h_kj_kg": round(h_rh1 / 1e3, 1)},
            "after_second_reheater": {"p_pa": round(p_msr_out), "t_c": round(ph(p_msr_out, h_rh2).T - 273.15, 2), "h_kj_kg": round(h_rh2 / 1e3, 1)},
            "lp_inlet": {"p_pa": round(p_lp_in), "t_c": round(st_lpin.T - 273.15, 2), "h_kj_kg": round(h_lp_in / 1e3, 1)},
            "lp_exhaust": {"p_pa": round(p_exh), "t_c": round(st_exh.T - 273.15, 2), "h_kj_kg": round(h_exh / 1e3, 1), "x": round(x_exh, 4)},
            "hotwell": {"p_pa": round(float(np.mean(shell_p))), "t_c": round(t_hw, 2), "h_kj_kg": round(h_hw / 1e3, 1)},
            "feedwater_to_sg": {"p_pa": round(p_fw_sg), "t_c": t_fw, "h_kj_kg": round(h_fw / 1e3, 1)},
        },
        "flows_kg_s": {"steam_total": round(m_s, 2), "steam_per_sg": round(m_sg, 2), "blowdown_total": round(m_bd, 2), "feedwater_total": round(m_fw, 2),
                       "hp_turbine": round(m_hp_v, 2), "hp_exhaust": round(m_hpe_v, 2), "moisture_drained": round(m_w_v, 2), "to_lp_turbines": round(m_vap_v, 2),
                       "lp_exhaust_to_condenser": round(m_exh_v, 2), "first_reheater_steam": round(rh1_v, 2), "second_reheater_live_steam": round(rh2_v, 2),
                       "heater_drain_to_condenser": round(f1, 2), "circulation_per_sg": round(m_rec, 2)},
        "powers_mw": {"nsss_thermal": round((q_core + q_rcp) / 1e6, 2), "core": round(q_core / 1e6, 2), "primary_pump_heat": round(q_rcp / 1e6, 2),
                      "to_secondary": round(q_sg_total / 1e6, 2), "hp_shaft": round(w_hp / 1e6, 2), "lp_shaft": round(w_lp / 1e6, 2),
                      "exhaust_loss": round(w_exh_loss / 1e6, 2), "shaft": round(w_shaft / 1e6, 2), "gross_electric": round(p_gross / 1e6, 2),
                      "condenser_duty": round(q_cond / 1e6, 2), "generator_mechanical_losses": round(l_gen_mech / 1e6, 2),
                      "condensate_pumps": round(w_cp / 1e6, 2), "feedwater_pumps": round(w_fp / 1e6, 2), "feedline_heat_loss": round(l_feedline / 1e6, 2),
                      "crossover_heat_loss": round(l_cross / 1e6, 2), "primary_heat_loss": round(l_primary / 1e6, 2)},
        "heaters": heaters,
        "condenser": {
            "shells": [{"shell": j + 1, "followed": j + 1 == k_shell, "p_pa": round(shell_p[j]), "t_sat_c": round(t_sat_shell[j], 2),
                        "cw_in_c": round(t_cw[j], 2), "cw_out_c": round(t_cw[j + 1], 2), "terminal_difference_k": round(ttd_shell[j], 2),
                        "steam_kg_s": round(m_exh_v / n_shell, 2), "exhaust_h_kj_kg": round(lp_each[j]["h_exh"] / 1e3, 1),
                        "exhaust_x": round(lp_each[j]["x_exh"], 4), "exhaust_velocity_ms": round(lp_each[j]["c_exh"], 1),
                        "lp_shaft_mw": round(lp_each[j]["w"] / 1e6, 2), "exhaust_loss_mw": round(lp_each[j]["w_loss"] / 1e6, 2),
                        "duty_mw": round(q_shell[j] / 1e6, 2)} for j in range(n_shell)],
            "cw_inlet_c": round(t_cw[0], 2), "cw_outlet_c": round(t_cw[-1], 2),
            "note": "multipressure, shells in series on the water side (WC-USAR 10.4.1.2.1); cw_outlet is the water leaving the last (hottest) shell",
        },
        "msr": {"moisture_removed_kg_s": round(m_w_v, 2), "steam_quality_in": round(x_hpe, 4), "steam_quality_after_separator": round(x_s, 4),
                "reheat_k": round(PL("msr.outlet_temperature") - tsat_c(p_msr_in), 1), "residence_time_s": round(seg_by["msr"]["t_exit_s"] - seg_by["msr"]["t_enter_s"], 3)},
        "efficiency_gross": round(p_gross / q_core, 4), "efficiency_gross_over_nsss": round(p_gross / (q_core + q_rcp), 4),
    }
    sg_out = {
        "z_m": [round(float(v), 4) for v in zg[::6]], "p_pa": [round(float(v)) for v in sg["p"][::6]], "t_c": [round(float(v), 2) for v in sg["t_c"][::6]],
        "quality": [round(float(v), 4) for v in sg["x"][::6]], "void_fraction": [round(float(v), 4) for v in sg["alpha"][::6]],
        "vapor_velocity_ms": [round(float(v), 3) for v in sg["u_g"][::6]], "liquid_velocity_ms": [round(float(v), 3) for v in sg["u_f"][::6]],
        "mass_flux_kg_m2s": [round(float(v), 1) for v in sg["g_flux"][::6]], "heat_fraction_below": [round(float(v), 4) for v in sg["phi"][::6]],
        "m2_start_z_m": round(z_m2, 4), "m2_start_source": "paths_nuclear" if m2_point else "loop_paths sg_tubes at 30 % of the arclength",
        "boiling_starts_z_m": round(sg["z_sat"], 3), "quality_at_m2_start": round(at(sg["x"], z_m2), 4), "void_at_m2_start": round(at(sg["alpha"], z_m2), 4),
        "vapor_velocity_at_m2_start_ms": round(at(sg["u_g"], z_m2), 3), "quality_bundle_exit": round(sg["x_exit"], 4), "void_bundle_exit": round(sg["alpha_exit"], 4),
        "circulation_ratio": cr, "recirculation_flow_kg_s": round(m_rec, 1), "downcomer_velocity_ms": round(v_dc, 3), "downcomer_area_m2": round(a_dc, 4),
        "inlet_subcooling_k": round(tsat_c(p_deck) - t_mixed_c, 2), "tube_ntu": round(sg["ntu"], 3),
        "overall_u_w_m2k": round(q_sg_total / n_sg / (G("steam_generator.heat_transfer_area") * lmtd(t_hot, t_cold, sg["t_sat_bundle"])), 0),
        "primary_lmtd_k": round(lmtd(t_hot, t_cold, sg["t_sat_bundle"]), 2),
        "steam_dome_pressure_pa": round(p_dome), "steam_nozzle_throat_velocity_ms": round(v_throat, 1), "steam_nozzle_velocity_ms": round(v_noz, 1),
        "separator_axial_velocity_ms": round(v_ax_sep, 2), "dryer_vane_velocity_ms": round(v_vane, 2), "dome_velocity_ms": round(v_dome, 2),
        "restrictor_permanent_loss_pa": round(dp_restr),
    }
    headline = {
        "gross_power_mw": round(p_gross / 1e6), "gross_efficiency_percent": round(100 * p_gross / q_core, 1),
        "nsss_thermal_power_mw": round((q_core + q_rcp) / 1e6), "condenser_duty_mw": round(q_cond / 1e6),
        "steam_flow_per_sg_kg_s": round(m_sg, 1), "steam_flow_total_kg_s": round(m_s), "feedwater_temperature_c": t_fw,
        "main_steam_velocity_ms": round(v_line, 1), "sg_steam_nozzle_throat_velocity_ms": round(v_throat), "steam_valve_throat_velocity_ms": round(v_valve_throat),
        "hp_turbine_transit_ms": round(t_hp_total * 1e3, 1), "lp_turbine_transit_ms": round(t_lp_total * 1e3, 1),
        "hp_stage_transit_ms_range": [round(min(k["transit_s"] for k in kin_hp) * 1e3, 2), round(max(k["transit_s"] for k in kin_hp) * 1e3, 2)],
        "lp_stage_transit_ms_range": [round(min(k["transit_s"] for k in kin_lp) * 1e3, 2), round(max(k["transit_s"] for k in kin_lp) * 1e3, 2)],
        "lp_last_stage_exit_velocity_ms": round(c_exh), "lp_exhaust_quality": round(x_exh, 3),
        "condenser_pressure_per_shell_pa": [round(p_j) for p_j in shell_p], "condensing_temperature_per_shell_c": [round(t_, 2) for t_ in t_sat_shell],
        "cw_outlet_temperature_per_shell_c": [round(t_, 2) for t_ in t_cw[1:]], "condenser_terminal_difference_per_shell_k": [round(t_, 2) for t_ in ttd_shell],
        "msr_residence_s": round(cycle["msr"]["residence_time_s"], 2),
        "followed_path_time_s": round(t_followed, 1), "secondary_loop_time_s": round(t_end, 1), "secondary_loop_time_min": round(t_end / 60, 2),
        "m2_vapor_velocity_at_start_ms": sg_out["vapor_velocity_at_m2_start_ms"], "m2_start_height_m": round(z_m2, 2),
        "sg_exit_quality": sg_out["quality_bundle_exit"], "sg_mean_residence_s": round(sg_res, 1),
        "secondary_loop_time_mean_s": round(t_end - (segments[18]["t_exit_s"] - segments[17]["t_exit_s"]) + sg_res, 1),
        "secondary_water_inventory_model_t": round(inv_model / 1e3), "secondary_water_inventory_plant_t": round(PL("condensate_feedwater.secondary_inventory") / 1e3), "hotwell_residence_s": round(seg_by["hotwell"]["t_exit_s"] - seg_by["hotwell"]["t_enter_s"], 1),
    }
    # ---------------------------------------------------------------- checks
    gross_ref = PL("turbine.gross_power")
    checks = [
        check("energy balance closes within 1 % (thermal in = gross + condenser + losses)", abs(e_in - e_out) / e_in < 0.01,
              f"in {e_in / 1e6:.1f} MW, out {e_out / 1e6:.1f} MW, error {100 * (e_in - e_out) / e_in:.3f} %"),
        check("SG secondary energy consistent with the cycle (steam x enthalpy rise = heat to secondary)", abs(sg_energy - q_sg_total) / q_sg_total < 1e-3,
              f"{sg_energy / 1e6:.1f} vs {q_sg_total / 1e6:.1f} MW"),
        check("mass balance of the cycle closes (condenser inflow = feedwater)", mass_closure < 1e-6, f"{mass_closure:.1e}"),
        check("gross power within 5 % of turbine.gross_power", abs(p_gross - gross_ref) / gross_ref < 0.05,
              f"{p_gross / 1e6:.1f} MW vs {gross_ref / 1e6:.0f} MW ({100 * (p_gross - gross_ref) / gross_ref:+.1f} %)"),
        check("steam flow per SG within 3 % of plant.json", abs(m_sg - PL("sg_secondary.steam_flow_per_sg")) / PL("sg_secondary.steam_flow_per_sg") < 0.03,
              f"{m_sg:.1f} vs {PL('sg_secondary.steam_flow_per_sg')} kg/s"),
        check("condenser duty within 5 % of plant.json condenser.duty_w", abs(q_cond - optional("condenser.duty_w", q_cond)) / optional("condenser.duty_w", q_cond) < 0.05,
              f"{q_cond / 1e6:.0f} vs {optional('condenser.duty_w', q_cond) / 1e6:.0f} MW"),
        check("LP exhaust flow within 12 % of plant.json condenser.steam_flow", abs(m_exh_v - optional("condenser.steam_flow", m_exh_v)) / optional("condenser.steam_flow", m_exh_v) < 0.12,
              f"{m_exh_v:.0f} vs {optional('condenser.steam_flow', m_exh_v):.0f} kg/s"),
        check("all extraction flows positive", min(e_val) > 0 and rh1_v > 0 and rh2_v > 0, f"min {min(e_val):.1f} kg/s"),
        check("heater terminal temperature differences between 0 and 8 K", all(0.0 <= t_ <= 8.0 for t_ in ttd_actual),
              ", ".join(f"{t_:.1f}" for t_ in ttd_actual)),
        check("SG exit quality equals x_out / circulation ratio", abs(sg["x_exit"] - x_out / cr) < 0.01, f"{sg['x_exit']:.3f} vs {x_out / cr:.3f}"),
        check("SG implied overall heat transfer coefficient 2500 to 9000 W/m2K", 2500 <= sg_out["overall_u_w_m2k"] <= 9000, f"{sg_out['overall_u_w_m2k']:.0f}"),
        check("LP last stage exit velocity below 350 m/s and exhaust quality above 0.85 (all three LP turbines)",
              all(e["c_exh"] < 350 and e["x_exh"] > 0.85 for e in lp_each),
              ", ".join(f"{e['c_exh']:.0f} m/s x {e['x_exh']:.3f}" for e in lp_each)),
        check("condenser: condensing temperature minus cooling water outlet at least 2 K in every shell", min(ttd_shell) >= 2.0,
              ", ".join(f"{t_:.2f}" for t_ in ttd_shell) + " K (steam " + ", ".join(f"{t_:.1f}" for t_ in t_sat_shell) + " C, water out "
              + ", ".join(f"{t_:.1f}" for t_ in t_cw[1:]) + " C)"),
        check("shell pressures within 5 % of CAL-FSAR Table 10.4-1 (80 F water: 2.06/2.56/3.22 in Hga)",
              all(abs(shell_p[j] / (PR("condenser.callaway_design_pressure_inhg")[j] * INHG_TO_PA) - 1.0) < 0.05 for j in range(n_shell)),
              ", ".join(f"{shell_p[j] / INHG_TO_PA:.2f}" for j in range(n_shell)) + " in Hga"),
        check("cooling water leaves the condenser below the steam temperature of the last shell", t_cw[-1] < t_sat_shell[-1] - 2.0,
              f"{t_cw[-1]:.2f} C vs {t_sat_shell[-1]:.2f} C"),
        check("stage swirl angles below 85 degrees and axial velocities below stator exit velocity",
              all(k["swirl_deg"] < 85 and k["c_ax"] < k["c1"] for k in kin_hp + kin_lp),
              f"max swirl {max(k['swirl_deg'] for k in kin_hp + kin_lp):.1f} deg"),
        check("water inventory of the model within 20 % of plant.json secondary_inventory", abs(inv_model - PL("condensate_feedwater.secondary_inventory")) / PL("condensate_feedwater.secondary_inventory") < 0.20,
              f"{inv_model / 1e3:.0f} t vs {PL('condensate_feedwater.secondary_inventory') / 1e3:.0f} t"),
        check("followed molecule reaches the condenser (path time 5 to 120 s)", 5 < t_followed < 120, f"{t_followed:.1f} s"),
    ] + time_checks(segments)
    result = {
        "segments": segments,
        "molecule": {"columns": MOLECULE_COLUMNS, "samples": samples, "note": "t = 0 at m2_start, nonuniform sampling (dense in turbine rows); the last segment closes the loop at m2_start"},
        "headline": headline, "cycle": cycle, "stages": stage_rows, "sg": sg_out, "checks": checks,
        "assumptions": {
            "followed_condenser_shell": k_shell, "lp_chain_exhaust_pressure_pa": round(p_exh),
            "lp_turbines": "one per condenser shell, each at its own exhaust pressure; stage table, transit times and 3D path use the followed shell chain",
            "hp_extraction_points_from_text": optional("turbine.hp.extraction", ""), "lp_extraction_points_from_text": optional("turbine.lp.extraction", ""),
            "note": "tap pressures follow from the heater outlet temperatures (TTD), not from the stage numbers of the USAR text; the stage containing each tap is reported in cycle.taps",
        },
    }
    result["cycle"]["taps"] = [{"heater": i + 1, "p_tap_pa": round(p_tap[i]), "stage": _stage_of(chain_hp if i >= n_lp_h else chain_lp, p_tap[i]),
                                "turbine": "hp" if i >= n_lp_h else "lp"} for i in range(n_h)]
    result["_internal"] = {"m_fw": m_fw, "q_cond": q_cond, "q_shell": q_shell, "t_shell_out": None, "shell_p": shell_p, "k_shell": k_shell, "t_hw": t_hw, "p_exh": p_exh,
                           "x_exh": x_exh, "m_exh": m_exh_v, "h_exh": h_exh, "t_end": t_end, "t_followed": t_followed, "segments": segments, "profiles": profiles}
    return result


def mean_p(lst):
    return float(np.mean(lst))


def lmtd(t_hot, t_cold, t_sat):
    d1, d2 = t_hot - t_sat, t_cold - t_sat
    return (d1 - d2) / math.log(d1 / d2)


def _stage_of(chain, p):
    for i, st in enumerate(chain):
        if st["p_in"] >= p >= st["p_out"] * (1 - 1e-12):
            return i + 1
    return None


def _from_speed(name, label, length, source, followed, s, v, temp, p, x):
    from secondary.lib1d import profile_from_speed
    return profile_from_speed(name, label, length, source, followed, s, v, temp, p, x)
