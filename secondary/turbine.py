"""Stage by stage mean line model of a steam turbine casing (one flow path).

Thermodynamics first (independent of the mass flow): the stage isentropic enthalpy drops are proportional to the square of the
mean blade speed (equal loading coefficient), scaled so that the last stage exits at the exhaust pressure. Stage efficiency is
`eta_dry x (1 - alpha x wetness at the stage inlet)` (Baumann rule). Kinematics second (needs the mass flow): axial velocity from
continuity on the mean annulus, nozzle exit velocity from the stage enthalpy drop (reaction R), swirl angle, rotor exit swirl from
the Euler work, transit times row by row.
"""
import math

import numpy as np
from iapws import IAPWS97
from scipy.optimize import brentq

from secondary.lib1d import ph, quality


def h_isentropic(p_pa, s_j):
    return IAPWS97(P=p_pa / 1e6, s=s_j / 1e3).h * 1e3


def build_chain(p_in, h_in, p_exit, d_mean, eta_dry, alpha, rpm):
    """Expand from (p_in, h_in) to p_exit in len(d_mean) stages. Returns a list of stage dicts (per flow path)."""
    d_mean = np.asarray(d_mean, float)
    n = len(d_mean)
    blade_speed = math.pi * d_mean * rpm / 60.0
    weight = blade_speed ** 2
    st0 = ph(p_in, h_in)
    s0 = st0.s * 1e3
    dh_total_is = h_in - h_isentropic(p_exit, s0)
    p_floor = 800.0

    def run(lam):
        p, h = p_in, h_in
        stages = []
        for i in range(n):
            st = ph(p, h)
            s = st.s * 1e3
            wet = 1.0 - quality(st)
            dh_is = lam * weight[i]
            target = h - dh_is
            f = lambda po: h_isentropic(po, s) - target  # noqa: E731
            if f(p_floor) > 0:
                p_out = p_floor
            else:
                p_out = brentq(f, p_floor, p * (1 - 1e-9), rtol=1e-9, xtol=1e-3)
            eta = eta_dry * (1.0 - alpha * wet)
            h_out = h - eta * dh_is
            st_out = ph(p_out, h_out)
            stages.append({
                "p_in": p, "p_out": p_out, "h_in": h, "h_out": h_out, "eta": eta, "dh_is": dh_is, "dh": h - h_out,
                "x_in": quality(st), "x_out": quality(st_out), "t_in_c": st.T - 273.15, "t_out_c": st_out.T - 273.15,
                "rho_in": st.rho, "rho_out": st_out.rho, "u_blade": float(blade_speed[i]), "d_mean": float(d_mean[i]),
            })
            p, h = p_out, h_out
        return stages

    guess = dh_total_is / weight.sum()
    f_lam = lambda lam: run(lam)[-1]["p_out"] - p_exit  # noqa: E731
    lo, hi = 0.6 * guess, 1.5 * guess
    lam = brentq(f_lam, lo, hi, rtol=1e-7, xtol=1e-12 * guess)
    return run(lam)


def tap_state(stages, p_tap):
    """Steam state at pressure p_tap on the expansion line: enthalpy interpolated linearly in ln p inside the stage."""
    for st in stages:
        if st["p_in"] >= p_tap >= st["p_out"] * (1 - 1e-12):
            span = math.log(st["p_in"] / st["p_out"])
            f = math.log(st["p_in"] / p_tap) / span if span > 0 else 0.0
            h = st["h_in"] + f * (st["h_out"] - st["h_in"])
            return h, ph(p_tap, h)
    raise ValueError(f"tap pressure {p_tap:.0f} Pa outside the expansion {stages[0]['p_in']:.0f} to {stages[-1]['p_out']:.0f}")


def flows_per_stage(stages, m_in, taps):
    """taps: list of (p_tap, mass_flow) removed along the expansion. Returns (m_in_stage, m_out_stage) lists (same unit as m_in)."""
    taps = sorted(taps, key=lambda t: -t[0])
    out = []
    for st in stages:
        before = m_in - sum(m for p, m in taps if p >= st["p_in"] * (1 - 1e-9))
        after = m_in - sum(m for p, m in taps if p >= st["p_out"] * (1 - 1e-9))
        out.append((before, after))
    return out


def stage_work(stages, m_in, taps):
    """Shaft power (W) of one casing group with flow m_in at the inlet and extraction taps removing steam on the way.

    A tap at or above a stage inlet pressure is removed before that stage (same rule as flows_per_stage); a tap strictly inside a
    stage splits the stage work at the interpolated enthalpy."""
    taps = sorted(taps, key=lambda t: -t[0])
    total = 0.0
    for st in stages:
        m = m_in - sum(mt for p_t, mt in taps if p_t >= st["p_in"] * (1 - 1e-9))
        inside = [(p_t, mt) for p_t, mt in taps if st["p_in"] * (1 - 1e-9) > p_t > st["p_out"] * (1 + 1e-9)]
        pts = [st["h_in"]]
        span = math.log(st["p_in"] / st["p_out"])
        for p_t, _ in inside:
            pts.append(st["h_in"] + math.log(st["p_in"] / p_t) / span * (st["h_out"] - st["h_in"]))
        pts.append(st["h_out"])
        for k in range(len(pts) - 1):
            total += m * (pts[k] - pts[k + 1])
            if k < len(inside):
                m -= inside[k][1]
    return total


def kinematics(stages, m_flow, blade_h, axial_len, reaction, phi, blockage, rpm):
    """Per stage velocities and times for one flow path.

    m_flow: list of (m_in, m_out) per stage for one flow path (kg/s); blade_h, axial_len: lists (m).
    Returns the list of stage dicts completed with: c_ax, c1, c_u1, c2, c_u2, swirl_deg (stator exit, from the axial direction),
    transit_s, stator and rotor row data.
    """
    out = []
    c_prev = None
    cu_prev = 0.0
    for i, st in enumerate(stages):
        m = 0.5 * (m_flow[i][0] + m_flow[i][1])
        rho = math.sqrt(st["rho_in"] * st["rho_out"])
        area = math.pi * st["d_mean"] * blade_h[i] * blockage
        c_ax = m / (rho * area)
        c_ax_out = m_flow[i][1] / (st["rho_out"] * area)
        c1 = phi * math.sqrt(2.0 * (1.0 - reaction) * st["dh"])
        c1 = max(c1, 1.02 * c_ax)  # a stator cannot exit slower than the axial velocity
        cu1 = math.sqrt(max(c1 ** 2 - c_ax ** 2, 0.0))
        cu2 = cu1 - st["dh"] / st["u_blade"]  # Euler work = enthalpy drop
        c2 = math.hypot(c_ax, cu2)
        c_in = c_prev if c_prev is not None else c_ax
        cu_in = cu_prev if c_prev is not None else 0.0
        l_row = 0.5 * axial_len[i]
        rows = []
        for name, ca, cb, cua, cub in (("stator", c_in, c1, cu_in, cu1), ("rotor", c1, c2, cu1, cu2)):
            cu_rms = math.sqrt(0.5 * (cua ** 2 + cub ** 2))
            rows.append({"row": name, "axial_m": l_row, "path_m": l_row * math.sqrt(1.0 + (cu_rms / c_ax) ** 2),
                         "time_s": l_row / c_ax, "c_start": ca, "c_end": cb})
        out.append({**st, "m_flow": m, "rho": rho, "area": area, "c_ax": c_ax, "c_ax_out": c_ax_out, "c1": c1, "c_u1": cu1, "c2": c2, "c_u2": cu2,
                    "swirl_deg": math.degrees(math.atan2(cu1, c_ax)), "rows": rows,
                    "transit_s": sum(r["time_s"] for r in rows), "axial_len": axial_len[i], "blade_h": blade_h[i],
                    "path_m": sum(r["path_m"] for r in rows)})
        c_prev, cu_prev = c2, cu2
    return out
