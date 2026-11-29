"""Post-processing of the tower CFD: streamlines, plume points, summary.md, PNG slices.

    python3 post.py [coarse|fine]        env TOWER_CASE selects another case directory
Reads the converged cell-centre fields (latest time, all processors), writes out/cfd_tower/*.
"""
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fields_io  # noqa: E402
from common import (CASE, GRAV, HERE, OUT, P, PL, RD, Ambient, Tower, qsat, tower_radius)  # noqa: E402


def rho_moist(p, T, qv, ql):
    return p / (RD * T * (1.0 + 0.608 * qv - ql))


# ------------------------------------------------------------------------------------------------
class Fields:
    def __init__(self):
        d = fields_io.load()
        self.time = d["time"]
        self.C, self.V, self.U = d["C"], d["V"], d["U"]
        self.T, self.qv, self.ql, self.qt, self.p = d["T"], d["qv"], d["ql"], d["qt"], d["p"]
        self.rho = rho_moist(self.p, self.T, self.qv, self.ql)
        self.r = np.hypot(self.C[:, 0], self.C[:, 1])
        self.dz = np.cbrt(self.V)
        self.tree = cKDTree(self.C)

    def interp(self, pts, arr, k=8):
        d, idx = self.tree.query(pts, k=k, workers=-1)
        w = 1.0 / np.maximum(d, 1e-3) ** 2
        w /= w.sum(axis=1, keepdims=True)
        a = arr[idx]
        return (a * w[..., None]).sum(axis=1) if a.ndim == 3 else (a * w).sum(axis=1)


def plane_flow(f, tw, zp, rmax, half=2.5):
    """Mass flow (kg/s) up through the horizontal plane z = zp inside radius rmax: volume-weighted mean of rho w in the slab
    |z - zp| < half (robust against the octree layers) times the disc area."""
    m = (np.abs(f.C[:, 2] - zp) < half) & (f.r < rmax)
    mean = float((f.rho[m] * f.U[m, 2] * f.V[m]).sum() / f.V[m].sum())
    return mean * math.pi * rmax ** 2, m


def plane_means(f, m, w_mass):
    """Mass-flux weighted means of T (degC), qv, ql, rh over the selected cells."""
    w = np.maximum(w_mass[m], 0.0)
    w = w / max(w.sum(), 1e-12)
    T, qv, ql = f.T[m], f.qv[m], f.ql[m]
    rh = qv / qsat(T, f.p[m])
    return {"T_c": float((w * (T - 273.15)).sum()), "qv_gkg": float((w * qv).sum() * 1e3), "ql_gkg": float((w * ql).sum() * 1e3),
            "rh": float((w * np.minimum(rh, 1.0)).sum()), "w_ms": float((w * f.U[m, 2]).sum())}


# ------------------------------------------------------------------------------------------------
def seeds_local(tw, f):
    n_r, n_a = P("n_seed_rings"), P("n_seed_per_ring")
    rfill = tower_radius(tw.fill_top)
    z = tw.fill_top + 0.2
    pts = []
    for i in range(n_r):
        rr = rfill * (0.1 + 0.8 * (i + 0.5) / n_r)
        for j in range(n_a):
            a = 2 * math.pi * (j + 0.5 * (i % 2)) / n_a
            pts.append([rr * math.cos(a), rr * math.sin(a), z])
    hero_src = "0.6 x fill radius facing -80 deg (out/paths_site.json absent)"
    hero = None
    pj = os.path.join(os.path.dirname(OUT), "paths_site.json")
    if os.path.exists(pj):
        try:
            site = json.load(open(pj))["points"]["m3_evaporation"]
            hero = tw.to_local(np.array(site))
            hero_src = "m3_evaporation of out/paths_site.json"
        except Exception:
            hero = None
    if hero is None:
        a = math.radians(-80.0)
        sx = tw.center[0] + 0.6 * rfill * math.cos(a)
        sy = tw.center[1] + 0.6 * rfill * math.sin(a)
        hero = tw.to_local(np.array([sx, sy, tw.grade_z + z]))
    pts.append(list(hero))
    return np.array(pts, float), hero_src


def track(f, tw, seeds):
    """RK2 streamline tracking on the cell-centre velocity; lines slide along the shell (inside it) and the ground."""
    tmax, dmax = P("track_max_time_s"), P("track_max_distance_m")
    n = len(seeds)
    pos = seeds.copy()
    alive = np.ones(n, bool)
    paths = [[pos[i].copy()] for i in range(n)]
    times = [[0.0] for _ in range(n)]
    t = np.zeros(n)
    top_exit = np.zeros(n, bool)
    z_end = tw.H
    for it in range(60000):
        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        p = pos[idx]
        step = np.where(p[:, 2] < z_end + 30.0, 0.5, 2.0)
        u1 = f.interp(p, f.U)
        s1 = np.linalg.norm(u1, axis=1)
        pm = p + 0.5 * step[:, None] * u1 / np.maximum(s1, 1e-9)[:, None]
        u2 = f.interp(pm, f.U)
        s2 = np.linalg.norm(u2, axis=1)
        pn = p + step[:, None] * u2 / np.maximum(s2, 1e-9)[:, None]
        # inside the tower: stay inside the shell (slide along it)
        rr = np.hypot(pn[:, 0], pn[:, 1])
        inside = (p[:, 2] < z_end) & (np.hypot(p[:, 0], p[:, 1]) < np.array([tower_radius(z) for z in p[:, 2]]) + 0.2)
        rs = np.array([tower_radius(min(max(z, 0.0), z_end)) for z in pn[:, 2]])
        lim = inside & (pn[:, 2] < z_end) & (rr > rs - 0.6)
        if lim.any():
            sc = (rs[lim] - 0.6) / rr[lim]
            pn[lim, 0] *= sc
            pn[lim, 1] *= sc
        pn[:, 2] = np.maximum(pn[:, 2], 0.3)
        dt = step / np.maximum(0.5 * (s1 + s2), 1e-3)
        for j, i in enumerate(idx):
            pos[i] = pn[j]
            t[i] += dt[j]
            paths[i].append(pn[j].copy())
            times[i].append(t[i])
        crossed = (p[:, 2] < z_end) & (pn[:, 2] >= z_end)
        top_exit[idx[crossed & (np.hypot(pn[:, 0], pn[:, 1]) < tower_radius(z_end) + 1.0)]] = True
        dist = np.hypot(pn[:, 0], pn[:, 1])
        out = (t[idx] > tmax) | (dist > dmax) | (pn[:, 0] > f.C[:, 0].max() - 20) | (np.abs(pn[:, 1]) > f.C[:, 1].max() - 20) | (pn[:, 2] > f.C[:, 2].max() - 10)
        stuck = (0.5 * (s1 + s2) < 1e-3) & (p[:, 2] > 1.0)
        alive[idx[out | stuck]] = False
    return [np.array(x) for x in paths], [np.array(x) for x in times], top_exit


def resample(path, time_s, spacing=2.0):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    k = np.arange(0.0, s[-1], spacing)
    k = np.concatenate([k, [s[-1]]])
    out = np.stack([np.interp(k, s, path[:, i]) for i in range(3)], axis=1)
    return out, np.interp(k, s, time_s)


def build_streamlines(f, tw):
    seeds, hero_src = seeds_local(tw, f)
    paths, times, top_exit = track(f, tw, seeds)
    lines = []
    for i, (pa, ti) in enumerate(zip(paths, times)):
        if len(pa) < 3:
            continue
        pts, tt = resample(pa, ti)
        T = f.interp(pts, f.T)
        qv = f.interp(pts, f.qv)
        ql = np.maximum(f.interp(pts, f.ql), 0.0)
        pp = f.interp(pts, f.p)
        rh = np.minimum(qv / qsat(T, pp), 1.0)
        seg = ["tower_air" if z < tw.H else "plume" for z in pts[:, 2]]
        site = tw.to_site(pts)
        lines.append({"seed": [round(float(v), 3) for v in tw.to_site(seeds[i])], "hero": bool(i == len(seeds) - 1),
                      "points": np.round(site, 3).tolist(), "time_s": np.round(tt, 3).tolist(),
                      "temp_c": np.round(T - 273.15, 3).tolist(), "q_kgkg": np.round(qv, 6).tolist(),
                      "rh": np.round(rh, 4).tolist(), "lwc_gkg": np.round(ql * 1e3, 4).tolist(), "segment": seg,
                      "left_through_top": bool(top_exit[i])})
    return lines, hero_src, top_exit


# ------------------------------------------------------------------------------------------------
def plume_points(f, tw, max_points=200000, thr=0.005):
    m = f.ql * 1e3 > thr
    C, lw, V = f.C[m], f.ql[m] * 1e3, f.V[m]
    h = float(np.cbrt(V).min()) if len(V) else 1.0
    h = max(h, 1.0)
    while True:
        key = np.floor(C / h).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        cnt = np.bincount(inv)
        if len(cnt) <= max_points:
            break
        h *= 1.25
    wsum = np.bincount(inv, weights=V)
    pts = np.stack([np.bincount(inv, weights=C[:, i] * V) / wsum for i in range(3)], axis=1)
    lwc = np.bincount(inv, weights=lw * V) / wsum
    site = tw.to_site(pts)
    arr = np.c_[site, lwc]
    return {"cell_m": round(h, 3), "n_cells_visible": int(m.sum()), "threshold_gkg": thr,
            "points": np.round(arr, 4).tolist()}, pts, lwc


# ------------------------------------------------------------------------------------------------
def colormap(x, stops):
    x = np.clip(x, 0, 1)
    xs = np.array([s[0] for s in stops])
    cols = np.array([s[1] for s in stops], float)
    return np.stack([np.interp(x, xs, cols[:, i]) for i in range(3)], axis=-1).astype(np.uint8)


VIRIDIS = [(0, (68, 1, 84)), (0.25, (59, 82, 139)), (0.5, (33, 145, 140)), (0.75, (94, 201, 98)), (1, (253, 231, 37))]
INFERNO = [(0, (0, 0, 4)), (0.25, (87, 16, 110)), (0.5, (188, 55, 84)), (0.75, (249, 142, 9)), (1, (252, 255, 164))]
CLOUD = [(0, (20, 30, 60)), (0.2, (60, 90, 140)), (0.6, (200, 215, 235)), (1, (255, 255, 255))]


def slice_png(f, tw, arr, vmin, vmax, stops, title, unit, path, xr, zr, ppm):
    nx, nz = int((xr[1] - xr[0]) * ppm), int((zr[1] - zr[0]) * ppm)
    xs = xr[0] + (np.arange(nx) + 0.5) / ppm
    zs = zr[1] - (np.arange(nz) + 0.5) / ppm
    X, Z = np.meshgrid(xs, zs)
    q = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], axis=1)
    _, idx = f.tree.query(q, k=1, workers=-1)
    val = arr[idx].reshape(nz, nx)
    img = Image.fromarray(colormap((val - vmin) / (vmax - vmin), stops))
    dr = ImageDraw.Draw(img)
    # shell outline (both sides) and fill layers
    zz = np.linspace(tw.h0, tw.H, 200)
    for sgn in (-1, 1):
        pts = [((sgn * tower_radius(z) - xr[0]) * ppm, (zr[1] - z) * ppm) for z in zz]
        dr.line(pts, fill=(255, 255, 255), width=2)
    dr.line([((-tower_radius(tw.fill_bottom) - xr[0]) * ppm, (zr[1] - tw.fill_bottom) * ppm),
             ((tower_radius(tw.fill_bottom) - xr[0]) * ppm, (zr[1] - tw.fill_bottom) * ppm)], fill=(255, 255, 255), width=1)
    pad = 30
    out = Image.new("RGB", (nx + 90, nz + 2 * pad), (255, 255, 255))
    out.paste(img, (0, pad))
    d = ImageDraw.Draw(out)
    d.text((6, 6), f"{title} [{unit}], plane through the axis along the wind (x' downwind, z above grade)", fill=(0, 0, 0))
    for k in range(5):
        y = pad + int(k / 4 * (nz - 1))
        v = vmax - (vmax - vmin) * k / 4
        d.rectangle([nx + 8, y - 1, nx + 20, y + 1], fill=(0, 0, 0))
        d.text((nx + 24, y - 5), f"{v:.3g}", fill=(0, 0, 0))
    for xv in range(int(math.ceil(xr[0] / 100) * 100), int(xr[1]) + 1, 100):
        xp = int((xv - xr[0]) * ppm)
        d.line([xp, pad + nz - 6, xp, pad + nz], fill=(255, 255, 255))
        d.text((xp + 2, pad + nz + 1 - 12), str(xv), fill=(255, 255, 255))
    out.save(path)


def slices(f, tw):
    Tc = f.T - 273.15
    xr_far, zr_far = (-150.0, 850.0), (0.0, 450.0)
    xr_nea, zr_nea = (-120.0, 120.0), (0.0, 200.0)
    speed = np.linalg.norm(f.U, axis=1)
    slice_png(f, tw, speed, 0, 12, VIRIDIS, "Air speed |U|", "m/s", os.path.join(OUT, "slice_velocity.png"), xr_far, zr_far, 1.0)
    slice_png(f, tw, speed, 0, 10, VIRIDIS, "Air speed |U|, tower", "m/s", os.path.join(OUT, "slice_velocity_tower.png"), xr_nea, zr_nea, 4.0)
    slice_png(f, tw, Tc, float(Tc.min()), 35.0, INFERNO, "Temperature", "degC", os.path.join(OUT, "slice_temperature.png"), xr_far, zr_far, 1.0)
    slice_png(f, tw, f.ql * 1e3, 0, max(0.8, float(np.percentile(f.ql * 1e3, 99.9))), CLOUD,
              "Visible plume, liquid water", "g/kg", os.path.join(OUT, "slice_plume.png"), xr_far, zr_far, 1.0)


# ------------------------------------------------------------------------------------------------
def last_row(path):
    rows = [l for l in open(path).read().splitlines() if l and not l.startswith("#")]
    return [float(x) for x in rows[-1].split()]


def solver_info():
    info = {}
    log = os.path.join(CASE, "log.towerFoam")
    if os.path.exists(log):
        txt = open(log, errors="ignore").read()
        times = re.findall(r"^Time = (\d+)", txt, re.M)
        info["iterations"] = int(times[-1]) if times else None
        last = txt.rsplit("\nTime = ", 1)[-1]
        res = {}
        for name, v in re.findall(r"Solving for (\w+), Initial residual = ([0-9.e+-]+)", last):
            res.setdefault(name, float(v))
        info["residuals"] = res
        ct = re.findall(r"ClockTime = (\d+) s", txt)
        info["clock_s"] = int(ct[-1]) if ct else None
    cm = os.path.join(CASE, "log.checkMesh")
    if os.path.exists(cm):
        t = open(cm, errors="ignore").read()
        m = re.search(r"cells:\s+(\d+)", t)
        info["cells"] = int(m.group(1)) if m else None
        m = re.search(r"Max skewness = ([0-9.]+)", t)
        info["max_skewness"] = float(m.group(1)) if m else None
        m = re.search(r"non-orthogonality Max: ([0-9.]+)", t)
        info["max_nonorth"] = float(m.group(1)) if m else None
    flows = {}
    for d, nm in (("flows", "inlet"), ("flowOut", "outlet"), ("flowLat", "lateral"), ("flowTop", "top")):
        q = os.path.join(CASE, "postProcessing", d, "0", "surfaceFieldValue.dat")
        if os.path.exists(q):
            flows[nm] = last_row(q)[1]
    info["patch_flows"] = flows
    return info


def main():
    quality = sys.argv[1] if len(sys.argv) > 1 else "fine"
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    tw = Tower()
    am = Ambient()
    f = Fields()
    print("fields loaded, time", f.time, "cells", len(f.V))

    # flows
    zf = tw.zones["eliminator"][1] + 3.0 if False else tw.elim + 3.0
    r_in = lambda z: tower_radius(z) - 1.0
    G1, m1 = plane_flow(f, tw, zf, r_in(zf))
    z_ex = tw.H - 3.0
    G2, m2 = plane_flow(f, tw, z_ex, r_in(z_ex) - 0.0)
    z_fe = 0.5 * (tw.elim + tw.H)
    G0, m0 = plane_flow(f, tw, z_fe, r_in(z_fe))
    fill_exit = plane_means(f, m1, f.rho * f.U[:, 2])
    tower_exit = plane_means(f, m2, f.rho * f.U[:, 2])
    A_ex = math.pi * tower_radius(z_ex) ** 2
    rho_ex = float((f.rho[m2] * np.maximum(f.U[m2, 2], 0)).sum() / max(np.maximum(f.U[m2, 2], 0).sum(), 1e-9))
    v_exit_mean = G2 / (rho_ex * A_ex)
    # draft: mean density deficit over the column inside the shell (r < 0.5 R) times g, from grade to the exit plane
    inner = (f.r < 0.5 * np.array([tower_radius(min(max(z, 0), tw.H)) for z in f.C[:, 2]])) & (f.C[:, 2] > tw.elim + 1) & (f.C[:, 2] < tw.H)
    z = f.C[inner, 2]
    drho = am.rho(z) - f.rho[inner]
    # layer average then integral
    bins = np.arange(tw.elim + 1, tw.H + 4.0, 4.0)
    bi = np.digitize(z, bins)
    dp_draft = 0.0
    for k in range(1, len(bins)):
        sel = bi == k
        if sel.any():
            dp_draft += float(np.average(drho[sel], weights=f.V[inner][sel])) * GRAV * (bins[k] - bins[k - 1])
    # plume
    pp, ppts, plwc = plume_points(f, tw)
    json.dump(pp, open(os.path.join(OUT, "plume_points.json"), "w"))
    vis = f.ql * 1e3 > 0.01
    outside = vis & ((f.C[:, 2] > tw.H) | (f.r > 80.0))
    plume_len = float(np.hypot(f.C[outside, 0], f.C[outside, 1]).max()) if outside.any() else 0.0
    plume_z = float(f.C[outside, 2].max()) if outside.any() else 0.0
    ym = np.abs(f.C[outside, 1]) if outside.any() else np.zeros(1)
    plume_w = float(np.percentile(ym, 99) * 2) if outside.any() else 0.0
    mean_dir = float(np.median(f.C[outside, 1] / np.maximum(f.C[outside, 0], 1))) if outside.any() else 0.0

    # streamlines
    lines, hero_src, top_exit = build_streamlines(f, tw)
    json.dump({"frame": "site", "module": "cfd_tower", "n_lines": len(lines), "hero_seed_source": hero_src,
               "grade_z": tw.grade_z, "lines": lines}, open(os.path.join(OUT, "streamlines.json"), "w"))
    frac_top = float(np.mean([ln["left_through_top"] for ln in lines]))
    slices(f, tw)

    # comparison with the 1D model and design values
    cmp = {}
    t1 = os.path.join(os.path.dirname(OUT), "tertiary1d.json")
    if os.path.exists(t1):
        try:
            cmp["for_cfd"] = json.load(open(t1)).get("for_cfd")
        except Exception:
            pass
    design_m3s = PL("cooling_tower.design_air_flow_m3s")
    info = solver_info()
    case_info = json.load(open(os.path.join(CASE, "case_info.json"))) if os.path.exists(os.path.join(CASE, "case_info.json")) else {}
    flows = info.get("patch_flows", {})
    bal = sum(flows.values()) if flows else None
    ref = abs(flows.get("inlet", 0.0)) or 1.0
    vol_ex = G2 / rho_ex
    L = []
    L.append("# Cooling tower CFD (OpenFOAM, towerFoam)\n")
    L.append(f"Quality `{quality}`, solution at iteration {f.time}, {len(f.V):,} cells.\n")
    L.append("## Key numbers\n")
    L.append(f"- Air mass flow through the tower: {G2:,.0f} kg/s at the exit plane (z = {z_ex:.1f} m), {G1:,.0f} kg/s above the drift eliminators, {G0:,.0f} kg/s at mid-height (z = {z_fe:.0f} m). Spread {100 * (max(G0, G1, G2) - min(G0, G1, G2)) / G2:.2f} %.")
    L.append(f"- Volume flow at the exit {vol_ex:,.0f} m3/s; design value in plant.json (`design_air_flow_m3s`) {design_m3s:,.0f} m3/s, ratio {vol_ex / design_m3s:.2f}.")
    L.append(f"- Mean exit speed (mass flow / (rho A), A = {A_ex:,.0f} m2): {v_exit_mean:.2f} m/s; typical 3 to 5 m/s.")
    L.append(f"- Draft (density deficit of the column against the ambient, integrated over the height above the eliminators): {dp_draft:.0f} Pa. Pressure loss of the zones at the flow found: see below.")
    L.append(f"- Fill exit (above the drift eliminators): T = {fill_exit['T_c']:.1f} degC, vapour {fill_exit['qv_gkg']:.1f} g/kg, liquid {fill_exit['ql_gkg']:.2f} g/kg, RH {100 * fill_exit['rh']:.0f} %, w = {fill_exit['w_ms']:.2f} m/s.")
    L.append(f"- Tower exit: T = {tower_exit['T_c']:.1f} degC, vapour {tower_exit['qv_gkg']:.1f} g/kg, liquid {tower_exit['ql_gkg']:.2f} g/kg, RH {100 * tower_exit['rh']:.0f} %, w = {tower_exit['w_ms']:.2f} m/s.")
    L.append(f"- Ambient: {am.T0 - 273.15:.1f} degC, RH {100 * am.RH:.0f} %, q = {am.q0 * 1e3:.2f} g/kg, wind {am.U10:.1f} m/s at 10 m (power law {am.alpha}), toward {tw.wind_toward:.0f} deg.")
    L.append(f"- Visible plume (liquid water > 0.01 g/kg): horizontal extent {plume_len:.0f} m from the axis, top at {plume_z:.0f} m above grade, width about {plume_w:.0f} m, drifts along +x' (downwind) with lateral ratio y/x = {mean_dir:+.3f} (0 means exactly along the wind).")
    L.append(f"- Heat to the air {case_info.get('duty_w', 0) / 1e6:,.0f} MW (condenser duty), latent fraction {case_info.get('latent_fraction', 0):.2f}, vapour source {case_info.get('vapor_kg_s', 0):.0f} kg/s (evaporation_fraction x circulating flow would give {PL('cooling_tower.evaporation_fraction') * PL('circulating_water.flow') * 1000:.0f} kg/s).")
    L.append("")
    L.append("## Checks\n")
    L.append(f"- Streamlines: {len(lines)}, {100 * frac_top:.0f} % leave through the top of the tower (acceptance 90 %). Hero line seed: {hero_src}. Lines stop at {P('track_max_distance_m'):.0f} m or {P('track_max_time_s'):.0f} s.")
    if flows:
        L.append(f"- Domain mass balance (patch sums of phi, kg/s): " + ", ".join(f"{k} {v:,.0f}" for k, v in flows.items()) + f"; imbalance {abs(bal):,.1f} kg/s = {100 * abs(bal) / ref:.3f} % of the inflow. The vapour added by the fill ({case_info.get('vapor_kg_s', 0):.0f} kg/s) is not in the continuity equation (air mass is conserved, see limits).")
    L.append(f"- Residuals at the last iteration (initial residuals): " + ", ".join(f"{k} {v:.1e}" for k, v in info.get("residuals", {}).items()))
    if cmp.get("for_cfd"):
        L.append(f"- 1D model `for_cfd`: {json.dumps(cmp['for_cfd'])[:600]}")
    else:
        L.append("- `out/tertiary1d.json` not present: no comparison with the 1D model; heat duty from plant.json (`condenser.duty_w`).")
    L.append("")
    L.append("## Zones (loss coefficients on the vertical superficial speed, dp = K rho v^2 / 2)\n")
    if case_info.get("zones"):
        for n, z_ in case_info["zones"].items():
            vv = G2 / (rho_ex * math.pi * tower_radius(0.5 * (tw.zones[n][0] + tw.zones[n][1])) ** 2)
            L.append(f"- {n}: K = {z_['K']}, resolved thickness {z_['t_eff_m']:.2f} m (nominal {z_['thickness_nominal_m']:.2f} m), {z_['cells']:,} cells, dp = {0.5 * 1.15 * vv ** 2 * z_['K']:.1f} Pa at the flow found.")
    L.append("")
    L.append("## Mesh and run\n")
    L.append(f"- Cells {info.get('cells', len(f.V)):,}, max non-orthogonality {info.get('max_nonorth')}, max skewness {info.get('max_skewness')}.")
    L.append(f"- Iterations {info.get('iterations')}, wall time {info.get('clock_s')} s ({(info.get('clock_s') or 0) / 3600:.2f} h).")
    L.append(f"- Post-processing time {time.time() - t0:.0f} s.")
    L.append("")
    L.append("## Limits\n")
    L.append("- Steady RANS (k-omega SST), no wind-induced distortion of the fill performance; the heat and vapour sources are imposed (duty fixed, no Merkel model): the air leaves with the state that the energy balance gives, not what the fill would reach.")
    L.append("- The vapour mass added by the fill (about 3 % of the tower air flow) is not added to the continuity equation; the buoyancy of the vapour (virtual temperature) and of the liquid water load is included.")
    L.append("- Condensation is an instantaneous saturation adjustment (liquid carried with the air, no fall-out, no droplet microphysics, drift droplets ignored).")
    L.append("- Columns of the air inlet ignored (open ring), rain zone as a porous zone.")
    L.append("- Residuals of the steady solver stay at a few 1e-3 to 1e-4: the plume shear layer and the wake of the tower are slightly unsteady.")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
