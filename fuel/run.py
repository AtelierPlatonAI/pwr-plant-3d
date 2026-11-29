"""Radial temperature profile of a fuel rod at mid-height of the core, and the fission numbers.

Run: secondary/.venv/bin/python fuel/run.py  -> writes out/fuel1d.json

Model (beginning of life, steady state, full power):
- axial chopped cosine (same extrapolation length as model1d/loop1d.py), linear heat rate from the core power, rod count, active height
- UO2 conductivity: Fink 2000 (100 % TD) with a Maxwell-Eucken porosity factor
- helium gap: MATPRO helium conductivity, hot gap from thermal expansion minus pellet relocation
- Zircaloy conductivity: MATPRO
- convection: Dittus-Boelter on the unit cell hydraulic diameter at the local coolant state, wall temperature capped by Jens-Lottes
  nucleate boiling when the single phase value would exceed it.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from secondary.lib1d import G, PL, Params, check, pt, ph, tsat_c  # noqa: E402

PR = Params(os.path.join(HERE, "params.json"))
MEV = 1.602176634e-13  # J


def k_uo2(t_c, porosity):
    """Fink 2000: k100 = 100 / (7.5408 + 17.692 t + 3.6142 t^2) + 6400 / t^2.5 exp(-16.35 / t), t = T/1000 K, W/m/K."""
    t = (t_c + 273.15) / 1000.0
    k100 = 100.0 / (7.5408 + 17.692 * t + 3.6142 * t * t) + 6400.0 / t ** 2.5 * math.exp(-16.35 / t)
    return k100 * (1.0 - porosity) / (1.0 + 0.5 * porosity)  # Maxwell-Eucken, spherical pores


def k_zry(t_c):
    """MATPRO Zircaloy: 7.51 + 2.09e-2 T - 1.45e-5 T^2 + 7.67e-9 T^3, T in K."""
    t = t_c + 273.15
    return 7.51 + 2.09e-2 * t - 1.45e-5 * t ** 2 + 7.67e-9 * t ** 3


def k_he(t_c):
    """MATPRO helium conductivity 2.639e-3 T^0.7085, T in K."""
    return 2.639e-3 * (t_c + 273.15) ** 0.7085


def extrapolation_length():
    path = os.path.join(ROOT, "model1d", "params.json")
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)["core_power_shape"]["extrapolation_length"]["v"]
    except (OSError, KeyError):
        return PR("extrapolation_length_m")


def coolant_mid_core():
    """Bulk water state at mid-height of the active core (average channel and hot channel)."""
    p = G("thermal_hydraulics.pressure")
    t_cold, t_hot = G("thermal_hydraulics.t_cold"), G("thermal_hydraulics.t_hot")
    m_tot, bypass = G("thermal_hydraulics.mass_flow_total"), G("thermal_hydraulics.core_bypass_fraction")
    h_cold, h_hot = pt(p, t_cold).h * 1e3, pt(p, t_hot).h * 1e3
    m_core = (1 - bypass) * m_tot
    dh_core = m_tot * (h_hot - h_cold) / m_core
    # chopped cosine is symmetric: half of the heat is released below mid-height
    h_mid = h_cold + 0.5 * dh_core
    h_hot_ch = h_cold + PR("hot_rod_radial_peaking") * 0.5 * dh_core
    area = None
    with open(os.path.join(ROOT, "data", "primary", "loop1d.json"), encoding="utf-8") as fh:
        for seg in json.load(fh)["segments"]:
            if seg["name"] == "core":
                area = seg["area_m2"]
    return p, h_mid, h_hot_ch, m_core, area


def film(p, h_j, m_core, area, q_flux, d_h):
    """Cladding outer wall temperature for a heat flux q_flux (W/m2) in a channel of hydraulic diameter d_h."""
    st = ph(p, h_j)
    rho, mu, k = st.rho, st.mu, st.k
    pr = mu * st.cp * 1e3 / k  # iapws Pr is not dimensionally consistent (cp in kJ/kg/K)
    u = m_core / (rho * area)
    re = rho * u * d_h / mu
    htc = 0.023 * re ** 0.8 * pr ** 0.4 * k / d_h
    t_bulk = st.T - 273.15
    t_dittus = t_bulk + q_flux / htc
    t_sat = tsat_c(p)
    dt_jl = 25.0 * (q_flux / 1e6) ** 0.25 * math.exp(-(p / 1e5) / 62.0)  # Jens-Lottes, q in W/m2, p in bar
    regime, t_wall = "single phase (Dittus-Boelter)", t_dittus
    if PR("wall_boiling_jens_lottes") and t_dittus > t_sat + dt_jl:
        t_wall = t_sat + dt_jl
        regime = "subcooled nucleate boiling (Jens-Lottes)"
    return {"t_bulk": t_bulk, "t_wall": t_wall, "htc": htc, "re": re, "pr": pr, "u": u, "regime": regime,
            "t_dittus": t_dittus, "t_sat": t_sat, "rho": rho}


def solve_rod(q_lin, t_wall_fn, geo, porosity):
    """Radial profile for a linear heat rate q_lin (W/m). t_wall_fn(q_flux) -> cladding outer temperature."""
    r_p, r_ci, r_co = geo["r_p"], geo["r_ci"], geo["r_co"]
    q_flux_co = q_lin / (2 * math.pi * r_co)
    t_co = t_wall_fn(q_flux_co)

    # cladding: dT/dr = -q_lin / (2 pi r k(T)), integrate inward from r_co
    r_clad = np.linspace(r_co, r_ci, 12)
    sol = solve_ivp(lambda r, y: [-q_lin / (2 * math.pi * r * k_zry(y[0]))], (r_co, r_ci), [t_co],
                    t_eval=r_clad, rtol=1e-9, atol=1e-9)
    t_clad = sol.y[0]
    t_ci = float(t_clad[-1])

    t_ps = t_ci + 400.0
    r_pel = np.linspace(r_p, 0.0, 41)
    for _ in range(60):
        sp = solve_ivp(lambda r, y: [-q_lin * r / (2 * math.pi * r_p ** 2 * k_uo2(y[0], porosity))], (r_p, 0.0), [t_ps],
                       t_eval=r_pel, rtol=1e-9, atol=1e-9)
        t_pel = sp.y[0]
        # area weighted mean pellet temperature
        t_mean = float(np.trapezoid(t_pel[::-1] * r_pel[::-1], r_pel[::-1]) * 2 / r_p ** 2)
        d_pellet = PR("uo2_expansion_per_k") * r_p * (t_mean - 20.0)
        d_clad = PR("zry_expansion_per_k") * r_ci * (0.5 * (t_ci + t_co) - 20.0)
        gap_hot = max((r_ci - r_p) - d_pellet + d_clad, 5e-6)
        gap_eff = gap_hot * (1.0 - PR("gap_relocation_fraction")) + PR("gap_jump_distance_m")
        h_gap = k_he(0.5 * (t_ps + t_ci)) / gap_eff
        t_ps_new = t_ci + q_lin / (2 * math.pi * r_p) / h_gap
        converged = abs(t_ps_new - t_ps) < 1e-4
        t_ps = t_ps_new if converged else 0.5 * (t_ps + t_ps_new)
        if converged:
            break
    r_up, t_up = r_pel[::-1], t_pel[::-1]
    profile = [[float(r), float(t)] for r, t in zip(r_up, t_up)]
    profile += [[float(r), float(t)] for r, t in zip(r_clad[::-1], t_clad[::-1])]  # r_ci .. r_co
    return {
        "profile": profile, "n_pellet": len(r_up), "t_center": float(t_up[0]), "t_pellet_surface": float(t_ps), "t_clad_inner": t_ci,
        "t_clad_outer": float(t_co), "q_flux_clad": q_flux_co, "gap_hot_m": gap_hot, "gap_eff_m": gap_eff,
        "h_gap": h_gap, "t_pellet_mean": t_mean, "q_lin": q_lin,
    }


def main():
    r_p, r_ci, r_co = PL("fuel.pellet_radius"), PL("fuel.clad_inner_radius"), PL("fuel.clad_outer_radius")
    pitch, rods = PL("fuel.pin_pitch"), PL("fuel.rod_count")
    height, power = G("core.active_height"), G("core.thermal_power")
    porosity = 1.0 - PR("pellet_density_fraction")
    geo = {"r_p": r_p, "r_ci": r_ci, "r_co": r_co}

    # linear heat rate (chopped cosine: mean of cos over the active height = sin(a/2)/(a/2), a = pi H / He)
    he = height + 2 * extrapolation_length()
    a = math.pi * height / he
    axial_peak = (a / 2) / math.sin(a / 2)
    q_avg_core = power * PR("fuel_heat_fraction") / (rods * height)  # core average rod, W/m
    q_mid_avg = q_avg_core * axial_peak
    q_mid_hot = q_mid_avg * PR("hot_rod_radial_peaking")

    p, h_mid, h_mid_hot, m_core, area = coolant_mid_core()
    d_h = 4.0 * (pitch ** 2 - math.pi * r_co ** 2) / (math.pi * 2 * r_co)

    avg = solve_rod(q_mid_avg, lambda q: film(p, h_mid, m_core, area, q, d_h)["t_wall"], geo, porosity)
    hot = solve_rod(q_mid_hot, lambda q: film(p, h_mid_hot, m_core, area, q, d_h)["t_wall"], geo, porosity)
    f_avg = film(p, h_mid, m_core, area, avg["q_flux_clad"], d_h)
    f_hot = film(p, h_mid_hot, m_core, area, hot["q_flux_clad"], d_h)

    # fission numbers
    e_fis = PL("fuel.fission_energy_mev")
    fissions_core = power / (e_fis * MEV)
    fissions_rod_m = q_mid_avg / (e_fis * MEV)  # per m of the average rod at mid-height
    pellet_volume = math.pi * r_p ** 2 * PR("pellet_length_m")
    fissions_pellet_hot = q_mid_hot / (math.pi * r_p ** 2) * pellet_volume / (e_fis * MEV)
    split = PR("energy_split_mev")
    total_released = sum(split.values())
    deposited = total_released - split["neutrinos"] + PR("capture_gamma_mev")
    fission = {
        "fissions_per_s_core": {"v": fissions_core, "st": "derived", "src": "core thermal power / (200 MeV x 1.602e-13 J/MeV)"},
        "fissions_per_s_per_m_avg_rod_midheight": {"v": fissions_rod_m, "st": "derived", "src": "linear heat rate of the average rod at mid-height"},
        "fissions_per_s_hot_pellet": {"v": fissions_pellet_hot, "st": "derived", "src": "volumetric power of the hot rod x pellet volume"},
        "fission_fragment_range_um": {"v": PR("fission_fragment_range_um"), "st": "physics", "src": PR.raw("fission_fragment_range_um")["src"]},
        "pellet_radius_over_range": {"v": r_p * 1e6 / PR("fission_fragment_range_um"), "st": "derived", "src": "pellet radius / fragment range"},
        "energy_split_mev": {"v": split, "st": "physics", "src": PR.raw("energy_split_mev")["src"]},
        "energy_total_released_mev": {"v": total_released, "st": "derived", "src": "sum of the split"},
        "energy_deposited_mev": {"v": deposited, "st": "derived", "src": "sum minus neutrinos plus capture gammas"},
        "fragment_share_of_deposited": {"v": split["fission_fragments_kinetic"] / deposited, "st": "derived", "src": "fragments heat the pellet where they stop"},
        "plutonium_share_end_of_cycle": {"v": PR("plutonium_share_end_of_cycle"), "st": "estimated", "src": PR.raw("plutonium_share_end_of_cycle")["src"]},
        "plutonium_line_fr": {"v": "Le plutonium 239, fabriqué à partir de l'uranium 238 pendant le cycle, assure environ un tiers des fissions en fin de cycle.",
                              "st": "estimated", "src": "caption proposal"},
    }

    prof = lambda r: [[round(x, 7), round(t, 2)] for x, t in r["profile"]]  # noqa: E731
    points = {
        "pellet_center_avg": [0.0, round(avg["t_center"], 1)], "pellet_center_hot": [0.0, round(hot["t_center"], 1)],
        "pellet_surface_avg": [r_p, round(avg["t_pellet_surface"], 1)], "pellet_surface_hot": [r_p, round(hot["t_pellet_surface"], 1)],
        "clad_inner_avg": [r_ci, round(avg["t_clad_inner"], 1)], "clad_inner_hot": [r_ci, round(hot["t_clad_inner"], 1)],
        "clad_outer_avg": [r_co, round(avg["t_clad_outer"], 1)], "clad_outer_hot": [r_co, round(hot["t_clad_outer"], 1)],
        "coolant_bulk_avg": [None, round(f_avg["t_bulk"], 1)], "coolant_bulk_hot": [None, round(f_hot["t_bulk"], 1)],
    }
    headline = {
        "linear_heat_rate_avg_kw_m": round(q_mid_avg / 1e3, 2), "linear_heat_rate_hot_kw_m": round(q_mid_hot / 1e3, 2),
        "linear_heat_rate_core_avg_kw_m": round(q_avg_core / 1e3, 2),
        "pellet_centerline_avg_c": round(avg["t_center"]), "pellet_centerline_hot_c": round(hot["t_center"]),
        "pellet_surface_avg_c": round(avg["t_pellet_surface"]), "pellet_surface_hot_c": round(hot["t_pellet_surface"]),
        "clad_inner_hot_c": round(hot["t_clad_inner"]), "clad_outer_avg_c": round(avg["t_clad_outer"]),
        "clad_outer_hot_c": round(hot["t_clad_outer"]),
        "clad_heat_flux_avg_mw_m2": round(avg["q_flux_clad"] / 1e6, 3), "clad_heat_flux_hot_mw_m2": round(hot["q_flux_clad"] / 1e6, 3),
        "gap_drop_hot_k": round(hot["t_pellet_surface"] - hot["t_clad_inner"]), "gap_hot_um": round(hot["gap_hot_m"] * 1e6, 1),
        "coolant_bulk_mid_avg_c": round(f_avg["t_bulk"], 1), "coolant_velocity_ms": round(f_avg["u"], 2),
        "film_htc_w_m2k": round(f_avg["htc"]), "wall_regime_hot": f_hot["regime"], "wall_regime_avg": f_avg["regime"],
        "fissions_per_s_core": float(f"{fissions_core:.3e}"), "fissions_per_s_hot_pellet": float(f"{fissions_pellet_hot:.3e}"),
        "fission_fragment_range_um": PR("fission_fragment_range_um"), "fragment_energy_mev": split["fission_fragments_kinetic"],
        "energy_deposited_mev": deposited,
    }
    n = hot["n_pellet"]
    decreasing = all(hot["profile"][i][1] >= hot["profile"][i + 1][1] - 1e-6 for i in range(len(hot["profile"]) - 1))
    checks = [
        check("fission rate x 200 MeV = core power", abs(fissions_core * e_fis * MEV - power) / power < 1e-9, f"{fissions_core:.3e} /s"),
        check("rods x active height x mean linear rate = fuel power", abs(q_avg_core * rods * height - power * PR("fuel_heat_fraction")) / power < 1e-9,
              f"{q_avg_core / 1e3:.2f} kW/m"),
        check("temperature decreases monotonically from pellet centre to cladding outside", decreasing,
              f"{hot['t_center']:.0f} -> {hot['t_clad_outer']:.0f} C"),
        check("hot pellet centerline below UO2 melting minus 300 K", hot["t_center"] < PR("uo2_melting_c") - 300,
              f"{hot['t_center']:.0f} C vs {PR('uo2_melting_c'):.0f} C"),
        check("hot cladding outer below 380 C", hot["t_clad_outer"] < 380.0, f"{hot['t_clad_outer']:.0f} C"),
        check("hot gap positive and below cold gap", 0 < hot["gap_hot_m"] <= r_ci - r_p, f"{hot['gap_hot_m'] * 1e6:.1f} um"),
        check("energy per fission: 207 MeV released, 200 MeV deposited", abs(deposited - e_fis) < 0.5, f"{total_released:.0f} / {deposited:.0f} MeV"),
        check("pellet profile points", n == 41, str(n)),
    ]
    result = {
        "profile_avg": prof(avg), "profile_hot": prof(hot), "points": points, "headline": headline, "fission": fission,
        "geometry_m": {"pellet_radius": r_p, "clad_inner_radius": r_ci, "clad_outer_radius": r_co, "pitch": pitch,
                       "note": "profile radii use the cold geometry; the hot gap is smaller (headline gap_hot_um)"},
        "coolant_mid_core": {"avg": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f_avg.items()},
                             "hot": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f_hot.items()}},
        "checks": checks,
        "model": "Fink 2000 UO2 conductivity, MATPRO helium and Zircaloy, Dittus-Boelter + Jens-Lottes, beginning of life, flat radial power",
    }
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "fuel1d.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    for k, v in headline.items():
        print(f"{k:34s} {v}")
    for c in checks:
        print(("OK   " if c["ok"] else "FAIL ") + c["name"] + " : " + c["value"])
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
