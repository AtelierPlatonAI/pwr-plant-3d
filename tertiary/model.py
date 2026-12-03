"""Tertiary circuit 1D model: condenser tubes, circulating water, cooling tower (Merkel), air path, liquid loop.

`run_tertiary()` returns the dictionary written to out/tertiary1d.json. See tertiary/README.md.
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pwr.geom import tower_radius  # noqa: E402
from secondary.lib1d import (G, GRAV, PL, Params, assemble, check, psat_pa, pt, seg_length, time_checks,  # noqa: E402
                             MOLECULE_COLUMNS, tsat_c, sat)
from secondary.model import cw_profile, make_profile, run_secondary  # noqa: E402

PR = Params(os.path.join(HERE, "params.json"))
P_ATM = PL("ambient.pressure")
CPW = 4.18  # kJ/kg/K, mean water heat capacity in the tower


# ---------------------------------------------------------------------------------------------------------------- air
def w_sat(t_c, p=P_ATM):
    ps = psat_pa(t_c)
    return 0.622 * ps / (p - ps)


def w_of(t_c, rh, p=P_ATM):
    pv = rh * psat_pa(t_c)
    return 0.622 * pv / (p - pv)


def i_air(t_c, w):
    return 1.006 * t_c + w * (2501.0 + 1.86 * t_c)  # kJ/kg dry air


def t_air_from(i, w):
    return (i - 2501.0 * w) / (1.006 + 1.86 * w)


def rho_moist(t_c, w, p=P_ATM):
    return p / (287.05 * (t_c + 273.15)) * (1 + w) / (1 + 1.608 * w)


def merkel_run(lam, t_hot, t_cold, t_a, w_in):
    """Counterflow integration with Lewis factor 1, from the water outlet (bottom) up to the hot water inlet.

    State (Tw, i, w) against xi = h_d a V / G: di = i_s(Tw) - i, dw = w_s(Tw) - w, dTw = di / (lam cpw).
    Returns xi_total, Merkel number xi_total / lam, and the arrays of the solution."""
    i_in = i_air(t_a, w_in)

    def rhs(xi, y):
        tw, i, w = y
        ws = w_sat(tw)
        di = i_air(tw, ws) - i
        return [di / (lam * CPW), di, ws - w]

    ev = lambda xi, y: y[0] - t_hot  # noqa: E731
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(rhs, (0, 40), [t_cold, i_in, w_in], events=ev, rtol=1e-8, atol=1e-10, dense_output=True)
    if sol.t_events[0].size == 0:
        return None
    return float(sol.t_events[0][0]), sol


def me_supply(lam):
    base = PR("merkel.fill_characteristic_per_m") * PL("cooling_tower.fill_height") + PR("merkel.spray_characteristic") + PR("merkel.rain_characteristic")
    return base * lam ** (-PR("merkel.lg_exponent"))


def solve_tower(t_hot, t_cold, t_a, rh):
    w_in = w_of(t_a, rh)

    def f(lam):
        res = merkel_run(lam, t_hot, t_cold, t_a, w_in)
        if res is None:
            return 10.0
        return res[0] / lam - me_supply(lam)

    lam = brentq(f, 0.35, 3.0, xtol=1e-6)
    xi_tot, sol = merkel_run(lam, t_hot, t_cold, t_a, w_in)
    return lam, xi_tot, sol, w_in


# ---------------------------------------------------------------------------------------------------------------- drops
def drop_fall(d, v0, height, air_up, rho_air=1.2, t_w=35.0):
    """Fall time (s) and end speed of a drop over `height` against an upward air stream."""
    rho_w = pt(P_ATM, t_w).rho
    mu_a = 1.8e-5

    def rhs(t, y):
        v = y[1]
        vr = v + air_up
        re = max(rho_air * abs(vr) * d / mu_a, 1e-6)
        cd = 24.0 / re * (1 + 0.15 * re ** 0.687)
        a = GRAV - 0.75 * cd * rho_air / (rho_w * d) * abs(vr) * vr
        return [v, a]

    ev = lambda t, y: y[0] - height  # noqa: E731
    ev.terminal = True
    sol = solve_ivp(rhs, (0, 30), [0.0, v0], events=ev, rtol=1e-8, atol=1e-10)
    return float(sol.t_events[0][0]), float(sol.y[1][-1])


def film_speed(l_plan, t_w):
    """Nusselt falling film on vertical sheets (both faces wetted): returns mean film velocity (m/s) and thickness (m)."""
    st = pt(P_ATM, t_w)
    gamma = l_plan / (2.0 / PR("tower_water_side.fill_sheet_spacing_m"))  # kg/(m s) per unit film width
    delta = (3 * st.mu * gamma / (st.rho ** 2 * GRAV)) ** (1 / 3)
    return gamma / (st.rho * delta), delta, 4 * gamma / st.mu


# ---------------------------------------------------------------------------------------------------------------- main
def run_tertiary(sec=None):
    sec = sec or run_secondary()
    inner = sec["_internal"]
    q_cond = inner["q_cond"]
    shell_p = list(inner["shell_p"])
    n_shell = len(shell_p)
    k_f = int(min(max(PR("condenser.followed_shell"), 1), n_shell))
    v_cw = PL("circulating_water.flow")
    t_in_cw = PL("circulating_water.cold_temperature")
    p_cw = 3.0e5
    rho_w_mean = pt(p_cw, t_in_cw + 8).rho
    m_cw = v_cw * rho_w_mean

    # ------------------------------------------------------------ condenser shells in series
    # duty of each shell from its own LP exhaust (secondary model); same water profile as the one that sets the shell pressures there
    q_shell = list(inner["q_shell"])
    t_shell = cw_profile(q_shell)
    t_out_cw = t_shell[-1]
    d_o, wall, l_tube = PL("condenser.tube_od"), PL("condenser.tube_wall"), PL("condenser.tube_length")
    d_i = d_o - 2 * wall
    n_tubes = int(PL("condenser.tube_count_per_shell"))
    a_i = math.pi / 4 * d_i ** 2
    v_tube = v_cw / (n_tubes * a_i)
    a_outer = n_tubes * math.pi * d_o * l_tube
    shells = []
    for j in range(n_shell):
        ts = tsat_c(shell_p[j])
        t0, t1 = t_shell[j], t_shell[j + 1]
        ntu = math.log((ts - t0) / (ts - t1))
        tm = 0.5 * (t0 + t1)
        st = pt(p_cw, tm)
        cp = st.cp * 1e3
        u_impl = ntu * m_cw * cp / a_outer
        re = st.rho * v_tube * d_i / st.mu
        h_i = 0.023 * re ** 0.8 * (st.mu * st.cp * 1e3 / st.k) ** 0.4 * st.k / d_i
        sl = sat(shell_p[j], 0)
        sv = sat(shell_p[j], 1)
        dt_film = max(ts - (tm + 3.0), 1.0)
        hfg = (sv.h - sl.h) * 1e3
        h_o = 0.725 * (sl.rho * (sl.rho - sv.rho) * GRAV * hfg * sl.k ** 3 / (sl.mu * d_o * dt_film)) ** 0.25 * PR("condenser.bundle_rows_condensate") ** (-1 / 6)
        r_wall = d_o * math.log(d_o / d_i) / (2 * PR("condenser.tube_conductivity_w_mk"))
        u_calc = PR("condenser.cleanliness_factor") / (1 / h_o + d_o / (d_i * h_i) + r_wall)
        shells.append({"shell": j + 1, "p_pa": shell_p[j], "t_sat_c": round(ts, 2), "t_in_c": round(t0, 2), "t_out_c": round(t1, 2),
                       "duty_mw": round(q_shell[j] / 1e6, 1), "ntu": round(ntu, 3), "terminal_difference_k": round(ts - t1, 2),
                       "u_implied_w_m2k": round(u_impl), "u_computed_w_m2k": round(u_calc), "tube_velocity_ms": round(v_tube, 3),
                       "h_tube_w_m2k": round(h_i), "h_shell_w_m2k": round(h_o)})
    rise = t_out_cw - t_in_cw

    def t_tube(j, frac):
        ntu = shells[j]["ntu"]
        ts, t0 = shells[j]["t_sat_c"], shells[j]["t_in_c"]
        return ts - (ts - t0) * math.exp(-ntu * frac)

    shape_of = lambda j: (lambda f: (1 - np.exp(-shells[j]["ntu"] * f)) / (1 - math.exp(-shells[j]["ntu"])))  # noqa: E731

    # ------------------------------------------------------------ geometry of the circulating water circuit
    z_g = PL("site.grade_z")
    z_pipe = PL("site.connections.cw_return_exit")[2]
    z_cond = z_pipe + PR("pipes.condenser_tube_height_above_pipe_m")
    z_spray = z_g + PL("cooling_tower.spray_above_grade")
    z_fill_top = z_g + PL("cooling_tower.fill_bottom_above_grade") + PL("cooling_tower.fill_height")
    z_fill_bot = z_g + PL("cooling_tower.fill_bottom_above_grade")
    z_surface = z_g - PR("pipes.basin_water_level_below_grade_m")
    xy_t = np.array(PL("site.cooling_tower_center_xy"), float)
    xy_ret = np.array(PL("site.connections.cw_return_exit")[:2], float)
    xy_sup = np.array(PL("site.connections.cw_supply_entry")[:2], float)
    xy_pump = np.array(PL("site.cw_pumphouse_center_xy"), float)
    r_base = PL("cooling_tower.base_radius")
    d_pipe = PL("circulating_water.pipe_id")
    n_pipe = int(PL("circulating_water.pipe_count"))
    a_pipe = math.pi / 4 * d_pipe ** 2
    v_pipe = v_cw / (n_pipe * a_pipe)
    ff = PR("pipes.friction_factor")

    l_ret_est = PR("pipes.return_routing_factor") * max(np.linalg.norm(xy_ret - xy_t) - r_base, 10.0)
    l_sup_est = PR("pipes.supply_routing_factor") * np.linalg.norm(xy_pump - xy_sup)
    l_riser_est = max(r_base - PR("pipes.riser_ring_radius_m"), 0.0) + (z_spray - z_pipe)
    l_dist = PR("tower_water_side.distribution_path_m")
    box_l = PR("condenser.box_path_length_m") if False else PR("condenser.box_path_length_m")
    q_vol = v_cw

    # ------------------------------------------------------------ tower: Merkel at the film ambient
    t_amb, rh = PL("ambient.dry_bulb"), PL("ambient.relative_humidity")
    t_hot, t_cold = t_out_cw, t_in_cw
    lam, xi_tot, sol, w_in = solve_tower(t_hot, t_cold, t_amb, rh)
    l_water = m_cw
    g_air = l_water / lam
    xi_sol = sol.sol
    y_top = xi_sol(xi_tot)
    t_a_out, w_out = t_air_from(y_top[1], y_top[2]), y_top[2]
    i_in, i_out = i_air(t_amb, w_in), y_top[1]
    evap = g_air * (w_out - w_in)
    evap_frac = evap / l_water
    q_tot_air = g_air * (i_out - i_in) * 1e3
    q_sens = g_air * (1.006 + 1.86 * w_in) * (t_a_out - t_amb) * 1e3
    q_lat = q_tot_air - q_sens
    c_fill = PR("merkel.fill_characteristic_per_m") * PL("cooling_tower.fill_height")
    c_spray, c_rain = PR("merkel.spray_characteristic"), PR("merkel.rain_characteristic")
    c_all = c_fill + c_spray + c_rain
    xi_rain, xi_fill = xi_tot * c_rain / c_all, xi_tot * c_fill / c_all
    t_rain_top = float(xi_sol(xi_rain)[0])
    t_fill_top = float(xi_sol(xi_rain + xi_fill)[0])
    zone_t = {"rain_in": t_rain_top, "fill_in": t_fill_top, "fill_out": t_rain_top, "rain_out": t_cold}
    # air state at the fill exit (top of the fill), after rain zone and fill; the spray zone is above it
    y_fill = xi_sol(xi_rain + xi_fill)
    t_a_fill_out = t_air_from(y_fill[1], y_fill[2])
    # fill and tower areas
    r_fill_out = r_base - PR("tower_water_side.fill_outer_margin_m")
    a_fill = math.pi * (r_fill_out ** 2 - PR("tower_water_side.fill_inner_radius_m") ** 2)
    rho_in = rho_moist(t_amb, w_in)
    v_fill = g_air * (1 + w_in) / (rho_in * a_fill)
    h_eff = PL("cooling_tower.height_above_grade") - (z_fill_top - z_g)
    rho_out_mean = rho_moist(t_a_out - 0.5 * PR("merkel.plume_adiabatic_cooling_k_per_km") * h_eff / 1000.0, w_out)
    dp_draft = GRAV * h_eff * (rho_in - rho_out_mean)
    k_req = dp_draft / (0.5 * rho_in * v_fill ** 2)
    air_vol_in = g_air * (1 + w_in) / rho_in

    # ------------------------------------------------------------ segments, followed fate
    profiles = []
    f_m3 = PR("condenser.m3_start_fraction")
    box_t = lambda vol: vol * rho_w_mean / m_cw  # noqa: E731
    # 0 condenser_tube: rest of the tube of the followed shell, then boxes and tubes of the next shells
    parts = [{"L": (1 - f_m3) * l_tube, "t": (1 - f_m3) * l_tube / v_tube, "T0": t_tube(k_f - 1, f_m3), "T1": t_shell[k_f], "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 10,
              "shape": lambda f, j=k_f - 1: (np.exp(-shells[j]["ntu"] * (f_m3 + (1 - f_m3) * f)) * -1 + np.exp(-shells[j]["ntu"] * f_m3)) / (np.exp(-shells[j]["ntu"] * f_m3) - np.exp(-shells[j]["ntu"]))}]
    for j in range(k_f, n_shell):
        parts.append({"L": box_l, "t": box_t(PR("condenser.inter_shell_box_volume_m3")), "T0": t_shell[j], "T1": t_shell[j], "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 4})
        parts.append({"L": l_tube, "t": l_tube / v_tube, "T0": t_shell[j], "T1": t_shell[j + 1], "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 12, "shape": shape_of(j)})
    tube_parts = parts
    # 1 outlet box
    box_out = [{"L": box_l, "t": box_t(PR("condenser.water_box_volume_m3")), "T0": t_out_cw, "T1": t_out_cw, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 8}]
    # 2 return pipe, 3 riser, 4 distribution
    ret = [{"L": l_ret_est, "t": l_ret_est / v_pipe, "T0": t_out_cw, "T1": t_out_cw - 0.1, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 14}]
    riser = [{"L": l_riser_est, "t": l_riser_est / v_pipe, "T0": t_out_cw - 0.1, "T1": t_out_cw - 0.1, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 12}]
    dist = [{"L": l_dist, "t": l_dist / PR("tower_water_side.distribution_velocity_ms"), "T0": t_out_cw - 0.1, "T1": t_out_cw - 0.1, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 10}]
    # 5 spray
    h_spray = z_spray - z_fill_top
    u_spray_air = v_fill
    t_spray, v_spray_end = drop_fall(PR("tower_water_side.spray_drop_diameter_m"), PR("tower_water_side.spray_exit_velocity_ms"), h_spray, u_spray_air, t_w=t_out_cw)
    spray = [{"L": h_spray, "t": t_spray, "T0": t_out_cw - 0.1, "T1": t_fill_top, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 10}]
    # 6 fill
    u_film, delta, re_film = film_speed(l_water / a_fill, 0.5 * (t_fill_top + t_rain_top))
    h_fill = PL("cooling_tower.fill_height")
    l_fill_est = h_fill * PR("tower_water_side.fill_path_factor")
    fill = [{"L": l_fill_est, "t": h_fill / u_film, "T0": t_fill_top, "T1": t_rain_top, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 14}]
    # 7 tower_air, 8 plume
    h0 = z_fill_top - z_g
    h_top = PL("cooling_tower.height_above_grade")
    hh = np.linspace(h0, h_top, 60)
    lapse = PR("merkel.plume_adiabatic_cooling_k_per_km")
    w_fill = float(y_fill[2])
    t_air_h = t_a_fill_out - lapse * (hh - h0) / 1000.0
    rho_h = np.array([rho_moist(tt, w_fill) for tt in t_air_h])
    area_h = np.array([math.pi * tower_radius(h) ** 2 for h in hh])
    area_h[0] = a_fill
    v_up = g_air * (1 + w_fill) / (rho_h * area_h)
    t_up = np.concatenate([[0], np.cumsum(np.diff(hh) / (0.5 * (v_up[1:] + v_up[:-1])))])
    path_f = PR("air_path.tower_path_factor")
    l_air_est = (h_top - h0) * path_f
    t_evap = zone_t["fill_out"]
    air_parts = []
    n_head = 4
    air_parts.append({"L": 3.0, "t": 3.0 / v_up[0], "T0": t_evap, "T1": float(t_air_h[0]), "p0": 0, "p1": 0, "x0": 1, "x1": 1, "n": 6,
                      "shape": lambda f: 1 - (1 - f) ** 3})
    for k in range(len(hh) - 1):
        air_parts.append({"L": (hh[k + 1] - hh[k]) * path_f, "t": t_up[k + 1] - t_up[k], "T0": float(t_air_h[k]), "T1": float(t_air_h[k + 1]), "p0": P_ATM - 1.2 * GRAV * (hh[k] - h0),
                          "p1": P_ATM - 1.2 * GRAV * (hh[k + 1] - h0), "x0": 1, "x1": 1, "n": 2})
    air_parts[0]["p0"] = air_parts[0]["p1"] = P_ATM
    v_exit = float(v_up[-1])
    ld, l_plume = PR("air_path.plume_decay_length_m"), PR("air_path.plume_length_m")
    zz = np.linspace(0, l_plume, 40)
    vp = np.maximum(v_exit / (1 + zz / ld), PR("air_path.plume_final_speed_floor_ms"))
    tp = np.concatenate([[0], np.cumsum(np.diff(zz) / (0.5 * (vp[1:] + vp[:-1])))])
    t_exit_air = float(t_air_h[-1])
    plume_parts = []
    for k in range(len(zz) - 1):
        plume_parts.append({"L": zz[k + 1] - zz[k], "t": tp[k + 1] - tp[k], "T0": t_amb + (t_exit_air - t_amb) * math.exp(-zz[k] / ld),
                            "T1": t_amb + (t_exit_air - t_amb) * math.exp(-zz[k + 1] / ld), "p0": P_ATM - 1.2 * GRAV * (h_top + zz[k]), "p1": P_ATM - 1.2 * GRAV * (h_top + zz[k + 1]),
                            "x0": 1, "x1": 1, "n": 1})

    # ------------------------------------------------------------ liquid fate
    r_h = z_fill_bot - z_surface
    t_rain, v_rain_end = drop_fall(PR("tower_water_side.rain_drop_diameter_m"), 0.0, r_h, v_fill, t_w=t_cold + 1)
    rain = [{"L": r_h, "t": t_rain, "T0": t_rain_top, "T1": t_cold, "p0": P_ATM, "p1": P_ATM, "x0": 0, "x1": 0, "n": 12}]
    v_basin = math.pi * PL("cooling_tower.basin_radius") ** 2 * PL("cooling_tower.basin_depth") * PR("tower_water_side.basin_fill_fraction") \
        * PR("tower_water_side.basin_effective_volume_fraction")
    t_basin = v_basin * pt(P_ATM, t_cold).rho / m_cw
    l_basin = PR("tower_water_side.basin_path_m")
    basin = [{"L": l_basin, "t": t_basin, "T0": t_cold, "T1": t_cold, "p0": P_ATM, "p1": P_ATM, "x0": 0, "x1": 0, "n": 14}]
    n_pump = int(PL("circulating_water.pump_count"))
    t_pump = PR("pipes.pump_water_volume_m3") * rho_w_mean / (m_cw / n_pump)
    pumps = [{"L": PR("pipes.pump_path_length_m"), "t": t_pump, "T0": t_cold, "T1": t_cold + 0.05, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 8}]
    supply = [{"L": l_sup_est, "t": l_sup_est / v_pipe, "T0": t_cold, "T1": t_cold, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 14}]
    box_in = [{"L": box_l, "t": box_t(PR("condenser.water_box_volume_m3")), "T0": t_cold, "T1": t_cold, "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 8}]
    up = []
    for j in range(k_f - 1):
        up.append({"L": l_tube, "t": l_tube / v_tube, "T0": t_shell[j], "T1": t_shell[j + 1], "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 12, "shape": shape_of(j)})
        up.append({"L": box_l, "t": box_t(PR("condenser.inter_shell_box_volume_m3")), "T0": t_shell[j + 1], "T1": t_shell[j + 1], "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 4})
    j = k_f - 1
    up.append({"L": f_m3 * l_tube, "t": f_m3 * l_tube / v_tube, "T0": t_shell[j], "T1": t_tube(j, f_m3), "p0": 0, "p1": 0, "x0": 0, "x1": 0, "n": 10,
               "shape": lambda f, j=j: (1 - np.exp(-shells[j]["ntu"] * f_m3 * f)) / (1 - math.exp(-shells[j]["ntu"] * f_m3))})

    # ------------------------------------------------------------ pressures along the liquid loop (from the pump suction)
    rho_c = rho_w_mean
    p_suc = P_ATM + rho_c * GRAV * (z_surface - z_pipe) - 3000.0
    p_end = P_ATM + PR("pipes.nozzle_pressure_drop_pa")
    k_box = 1.5
    pv = 0.5 * rho_c * v_pipe ** 2
    friction = {
        "cw_supply_pipe": ff * l_sup_est / d_pipe * pv, "cw_inlet_box": k_box * pv, "condenser_tube_upstream": None,
        "condenser_tube": None, "cw_outlet_box": k_box * pv, "cw_return_pipe": ff * l_ret_est / d_pipe * pv,
        "tower_riser": ff * l_riser_est / d_pipe * pv + 2 * pv, "tower_distribution": 0.5 * rho_c * PR("tower_water_side.distribution_velocity_ms") ** 2 * (1 + ff * l_dist / 1.0),
    }
    tube_dp = 0.02 * l_tube / d_i * 0.5 * rho_c * v_tube ** 2 + 1.5 * 0.5 * rho_c * v_tube ** 2
    n_up_tubes = (k_f - 1) + f_m3
    n_down_tubes = (1 - f_m3) + (n_shell - k_f)
    friction["condenser_tube_upstream"] = tube_dp * n_up_tubes
    friction["condenser_tube"] = tube_dp * n_down_tubes
    dz = {"cw_supply_pipe": 0.0, "cw_inlet_box": z_cond - z_pipe, "condenser_tube_upstream": 0.0, "condenser_tube": 0.0, "cw_outlet_box": z_pipe - z_cond,
          "cw_return_pipe": 0.0, "tower_riser": z_spray - z_pipe, "tower_distribution": 0.0}
    order = ["cw_supply_pipe", "cw_inlet_box", "condenser_tube_upstream", "condenser_tube", "cw_outlet_box", "cw_return_pipe", "tower_riser", "tower_distribution"]
    sum_other = sum(-rho_c * GRAV * dz[n] - friction[n] for n in order)
    dp_pump = p_end - p_suc - sum_other
    p_chain = {"cw_pumps": (p_suc, p_suc + dp_pump)}
    p = p_suc + dp_pump
    for n in order:
        p_next = p - rho_c * GRAV * dz[n] - friction[n]
        p_chain[n] = (p, p_next)
        p = p_next

    def with_p(parts_, name):
        a, b = p_chain[name]
        tot = sum(pp["L"] for pp in parts_)
        run = 0.0
        for pp in parts_:
            pp["p0"] = a + (b - a) * run / tot
            run += pp["L"]
            pp["p1"] = a + (b - a) * run / tot
        return parts_

    for nm, prts in (("condenser_tube", tube_parts), ("cw_outlet_box", box_out), ("cw_return_pipe", ret), ("tower_riser", riser),
                     ("tower_distribution", dist), ("cw_pumps", pumps), ("cw_supply_pipe", supply), ("cw_inlet_box", box_in), ("condenser_tube_upstream", up)):
        with_p(prts, nm)
    p_top = P_ATM + PR("pipes.nozzle_pressure_drop_pa")
    spray[0]["p0"], spray[0]["p1"] = p_top, P_ATM
    fill[0]["p0"] = fill[0]["p1"] = P_ATM

    # ------------------------------------------------------------ profiles (lengths from the 3D paths when they exist)
    def mk(name, label, parts_, module, followed, n=None):
        est = sum(pp["L"] for pp in parts_)
        length, src = seg_length(module, name, est)
        return make_profile(name, label, length, src, followed, parts_)

    followed = [
        mk("condenser_tube", "tube du condenseur", tube_parts, "turbine", True), mk("cw_outlet_box", "boîte à eau de sortie", box_out, "turbine", True),
        mk("cw_return_pipe", "conduite vers la tour", ret, "site", True), mk("tower_riser", "colonne montante", riser, "site", True),
        mk("tower_distribution", "distribution d'eau chaude", dist, "site", True), mk("tower_spray", "pulvérisation", spray, "site", True),
        mk("tower_fill", "corps d'échange", fill, "site", True), mk("tower_air", "montée dans la tour", air_parts, "cfd_tower", True),
        mk("plume", "panache", plume_parts, "cfd_tower", True),
    ]
    liquid = [
        mk("tower_rain", "zone de pluie", rain, "site", False), mk("tower_basin", "bassin", basin, "site", False),
        mk("cw_pumps", "pompes de circulation", pumps, "site", False), mk("cw_supply_pipe", "conduite d'amenée", supply, "site", False),
        mk("cw_inlet_box", "boîte à eau d'entrée", box_in, "turbine", False), mk("condenser_tube_upstream", "tube du condenseur (amont)", up, "turbine", False),
    ]
    liquid[-1].label_fr = "tube du condenseur"
    seg_f, samp_f, t_end_f = assemble(followed[:7])  # liquid up to the end of the fill
    seg_air, samp_air, t_end_air = assemble(followed[7:], t0=seg_f[-1]["t_exit_s"])
    for s_ in samp_air:
        s_[1] += 7
    seg_l, samp_l, t_end_l = assemble(liquid, t0=seg_f[-1]["t_exit_s"])
    for s_ in samp_l:
        s_[1] += 9
    segments = seg_f + seg_air + seg_l
    for s_, fl in zip(segments, [True] * 9 + [False] * 6):
        s_["followed"] = fl
    # the followed vapour fate: samples of the liquid part, then the air; liquid fate samples continue after the fill
    samples = samp_f + samp_air
    loop_time = t_end_l  # from m3_start to m3_start (liquid loop)
    t_fill_end = seg_f[-1]["t_exit_s"]
    sec_by = {s_["name"]: s_ for s_ in segments}
    n_pass = 1.0 / evap_frac
    headline = {
        "condenser_duty_mw": round(q_cond / 1e6, 1), "cw_flow_m3_s": v_cw, "cw_temperature_rise_k": round(rise, 2), "cw_outlet_temperature_c": round(t_out_cw, 2),
        "condensing_temperature_per_shell_c": [s_["t_sat_c"] for s_ in shells], "cw_terminal_difference_per_shell_k": [s_["terminal_difference_k"] for s_ in shells],
        "condenser_tube_velocity_ms": round(v_tube, 2), "condenser_tube_time_per_shell_s": round(l_tube / v_tube, 2),
        "m3_condenser_tube_time_s": round(sec_by["condenser_tube"]["t_exit_s"], 1), "cw_pipe_velocity_ms": round(v_pipe, 2),
        "cw_return_pipe_time_s": round(sec_by["cw_return_pipe"]["t_exit_s"] - sec_by["cw_return_pipe"]["t_enter_s"], 1),
        "time_to_evaporation_s": round(t_fill_end, 1), "air_mass_flow_kg_s": round(g_air), "air_volume_flow_inlet_m3_s": round(air_vol_in),
        "air_outlet_temperature_c": round(t_a_out, 1), "air_outlet_humidity_ratio": round(w_out, 4), "evaporation_percent": round(100 * evap_frac, 2),
        "evaporation_mass_flow_kg_s": round(evap, 1), "sensible_share_percent": round(100 * q_sens / q_tot_air, 1), "latent_share_percent": round(100 * q_lat / q_tot_air, 1),
        "design_evaporation_percent_plant_json": round(100 * PL("cooling_tower.evaporation_fraction"), 2),
        "design_air_volume_flow_m3_s_plant_json": PL("cooling_tower.design_air_flow_m3s"),
        "liquid_loop_time_s": round(loop_time - t_fill_end, 1), "liquid_loop_time_min": round((loop_time - t_fill_end) / 60, 1),
        "mean_passes_before_evaporation": round(n_pass, 1), "mean_time_before_evaporation_h": round(n_pass * (loop_time - t_fill_end) / 3600, 1),
        "spray_drop_flight_s": round(t_spray, 3), "fill_film_time_s": round(h_fill / u_film, 2), "fill_film_velocity_ms": round(u_film, 3),
        "rain_fall_time_s": round(t_rain, 2), "basin_residence_s": round(t_basin, 0), "air_velocity_in_fill_ms": round(v_fill, 2),
        "tower_exit_air_velocity_ms": round(v_exit, 2), "tower_air_time_s": round(sec_by["tower_air"]["t_exit_s"] - sec_by["tower_air"]["t_enter_s"], 1),
        "cw_pump_head_m": round(dp_pump / (rho_c * GRAV), 1),
    }
    tower = {
        "ambient": {"dry_bulb_c": t_amb, "relative_humidity": rh, "humidity_ratio": round(w_in, 5), "enthalpy_kj_kg": round(i_in, 2),
                    "wet_bulb_c_approx": round(brentq(lambda tw: i_air(tw, w_sat(tw)) - i_in, 0, 30), 2)},
        "water": {"flow_kg_s": round(l_water), "t_hot_c": round(t_hot, 2), "t_cold_c": t_cold, "range_k": round(t_hot - t_cold, 2),
                  "zone_temperatures_c": {k: round(v, 2) for k, v in zone_t.items()}},
        "merkel": {"l_over_g": round(lam, 4), "merkel_number_required": round(xi_tot / lam, 4), "merkel_number_supply": round(me_supply(lam), 4),
                   "zone_shares": {"rain": round(c_rain / c_all, 3), "fill": round(c_fill / c_all, 3), "spray": round(c_spray / c_all, 3)},
                   "fill_characteristic_per_m": PR("merkel.fill_characteristic_per_m"), "exponent": PR("merkel.lg_exponent"),
                   "note": "fill and zone characteristics are estimates (params), Lewis factor 1, evaporation heat of the lost water neglected in the water balance"},
        "air": {"mass_flow_dry_kg_s": round(g_air), "outlet_temperature_c": round(t_a_out, 2), "outlet_humidity_ratio": round(w_out, 5),
                "outlet_saturation_ratio": round(w_out / w_sat(t_a_out), 3), "fill_exit_temperature_c": round(t_a_fill_out, 2), "velocity_in_fill_ms": round(v_fill, 3),
                "fill_area_m2": round(a_fill)},
        "evaporation": {"mass_flow_kg_s": round(evap, 2), "fraction_of_circulating_flow": round(evap_frac, 5), "design_fraction_plant_json": PL("cooling_tower.evaporation_fraction"),
                        "sensible_mw": round(q_sens / 1e6, 1), "latent_mw": round(q_lat / 1e6, 1), "total_mw": round(q_tot_air / 1e6, 1)},
        "draft": {"effective_height_m": round(h_eff, 1), "buoyancy_pressure_pa": round(dp_draft, 1), "required_loss_coefficient": round(k_req, 1),
                  "plausible_range": PR("merkel.loss_coefficient_range"), "note": "pressure balance of the natural draft; K is the loss coefficient on the fill velocity pressure"},
        "fill_film": {"film_reynolds": round(re_film, 1), "film_thickness_um": round(delta * 1e6, 1), "film_velocity_ms": round(u_film, 3)},
        "drops": {"spray_flight_s": round(t_spray, 3), "spray_end_speed_ms": round(v_spray_end, 2), "rain_fall_s": round(t_rain, 3), "rain_end_speed_ms": round(v_rain_end, 2)},
        "basin": {"volume_m3": round(v_basin), "residence_s": round(t_basin, 1)},
        "pump": {"head_m": round(dp_pump / (rho_c * GRAV), 1), "power_mw": round(m_cw / rho_c * dp_pump / PR("pipes.pump_efficiency") / 1e6, 2)},
        "condenser_shells": shells,
    }
    for_cfd = {
        "fill_heat_duty_w": round(q_tot_air), "fill_sensible_w": round(q_sens), "fill_latent_w": round(q_lat),
        "vapor_mass_flow_kg_s": round(evap, 2), "air_mass_flow_dry_kg_s": round(g_air), "air_mass_flow_moist_kg_s": round(g_air * (1 + w_in)),
        "air_volume_flow_inlet_m3_s": round(air_vol_in), "design_air_volume_flow_m3_s": PL("cooling_tower.design_air_flow_m3s"),
        "water_mass_flow_kg_s": round(l_water), "water_inlet_temperature_c": round(t_hot, 2), "water_outlet_temperature_c": t_cold,
        "air_inlet_temperature_c": t_amb, "air_inlet_humidity_ratio": round(w_in, 5), "air_outlet_temperature_c": round(t_a_out, 2),
        "air_outlet_humidity_ratio": round(w_out, 5), "fill_exit_air_temperature_c": round(t_a_fill_out, 2), "evaporation_fraction": round(evap_frac, 5),
        "heat_release_zones_share": {"rain": round(c_rain / c_all, 3), "fill": round(c_fill / c_all, 3), "spray": round(c_spray / c_all, 3)},
        "ambient_pressure_pa": P_ATM,
    }
    gap = 0.0
    checks = [
        check("condenser duty = circulating flow x cp x temperature rise (1 %)", abs(m_cw * (pt(p_cw, t_out_cw).h - pt(p_cw, t_in_cw).h) * 1e3 - q_cond) / q_cond < 0.01,
              f"{q_cond / 1e6:.0f} MW, rise {rise:.2f} K, flow {v_cw} m3/s"),
        check("temperature rise within 1 K of the plant.json design rise", abs(rise - PL("circulating_water.temperature_rise")) < 1.0,
              f"{rise:.2f} K vs {PL('circulating_water.temperature_rise')} K"),
        check("each shell outlet below its saturation temperature (positive terminal difference)", all(s_["terminal_difference_k"] > 0.5 for s_ in shells),
              ", ".join(str(s_["terminal_difference_k"]) for s_ in shells)),
        check("condenser: condensing temperature minus cooling water outlet at least 2 K in every shell (and the water leaves below the last shell steam)",
              all(s_["t_sat_c"] - s_["t_out_c"] >= 2.0 for s_ in shells) and t_out_cw < shells[-1]["t_sat_c"] - 2.0,
              ", ".join(f"{s_['t_sat_c']:.2f}-{s_['t_out_c']:.2f}={s_['t_sat_c'] - s_['t_out_c']:.2f}" for s_ in shells) + " K"),
        check("implied overall U within 0.5 to 2 times the computed value (all shells)", all(0.5 < s_["u_implied_w_m2k"] / s_["u_computed_w_m2k"] < 2.0 for s_ in shells),
              ", ".join(f"{s_['u_implied_w_m2k']}/{s_['u_computed_w_m2k']}" for s_ in shells)),
        check("evaporation fraction between 1 and 2.5 %", 0.01 <= evap_frac <= 0.025, f"{100 * evap_frac:.2f} % (design {100 * PL('cooling_tower.evaporation_fraction'):.2f} %)"),
        check("Merkel demand equals supply", abs(xi_tot / lam - me_supply(lam)) < 1e-4, f"{xi_tot / lam:.3f}"),
        check("tower energy: air enthalpy gain = water heat release", abs(q_tot_air - l_water * CPW * (t_hot - t_cold) * 1e3) / q_tot_air < 1e-3, f"{q_tot_air / 1e6:.0f} MW"),
        check("air leaves saturated or with a small mist excess (below 10 %)", w_out <= w_sat(t_a_out) * 1.10, f"w {w_out:.4f} vs ws {w_sat(t_a_out):.4f}"),
        check("natural draft loss coefficient in the plausible range", PR("merkel.loss_coefficient_range")[0] <= k_req <= PR("merkel.loss_coefficient_range")[1], f"K = {k_req:.1f}"),
        check("air flow between 0.4 and 1.3 times the (hot summer) design air flow of plant.json", 0.4 <= air_vol_in / PL("cooling_tower.design_air_flow_m3s") <= 1.3,
              f"{air_vol_in:.0f} vs {PL('cooling_tower.design_air_flow_m3s'):.0f} m3/s"),
        check("CW pump head positive and below 60 m", 0 < dp_pump / (rho_c * GRAV) < 60, f"{dp_pump / (rho_c * GRAV):.1f} m"),
    ]
    checks += time_checks(seg_f, "followed ") + time_checks(seg_air, "air ") + time_checks(seg_l, "liquid fate ")
    result = {
        "segments": segments,
        "molecule": {"columns": MOLECULE_COLUMNS, "samples": samples, "note": "evaporation fate: segments 0..8, t = 0 at m3_start"},
        "molecule_liquid": {"columns": MOLECULE_COLUMNS, "samples": samp_l,
                            "note": "liquid fate after the fill (segments 9..14), same clock: starts at the end of tower_fill, ends at m3_start (loop closed)"},
        "headline": headline, "tower": tower, "for_cfd": for_cfd, "checks": checks,
    }
    return result
