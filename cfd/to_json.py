"""Convert the OpenFOAM results into out/cfd/streamlines.json, summary.md and two PNG slices.

    python cfd/to_json.py [coarse|fine]

Reads cfd/case/postProcessing (streamLines_*, slices, flow_*, press_*, ptot_*) and cfd/case/log.simpleFoam.
"""
import base64
import glob
import json
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pwr.geom import G  # noqa: E402
from make_geometry import nozzle_layout  # noqa: E402

CASE = os.path.join(HERE, "case")
POST = os.path.join(CASE, "postProcessing")
OUT = os.path.join(os.path.dirname(HERE), "out", "cfd")
STEP = 0.05  # resampling step along the lines (m)

with open(os.path.join(HERE, "params.json"), encoding="utf-8") as fh:
    PRM = json.load(fh)
RHO = PRM["computed"]["rho"]["v"]
POROSITY = PRM["porosity_core"]["v"]
LOOP1D_PATH = os.path.join(os.path.dirname(HERE), "out", "loop1d.json")
INLETS, OUTLETS = nozzle_layout()
R_VES = G("vessel.inner_radius")
R_BAR_I = G("internals.barrel_inner_radius")
R_BAR_O = G("internals.barrel_outer_radius")
R_CORE = G("core.equivalent_radius")
Z_BAR_BOT = G("internals.barrel_bottom_z")
Z_C0 = G("internals.lower_core_plate_z")
Z_C1 = G("internals.upper_core_plate_z0")
R_IN = G("vessel.inlet_nozzle_id") / 2.0
R_OUT = G("vessel.outlet_nozzle_id") / 2.0
R_END = G("vessel.nozzle_end_radius")


# ------------------------------------------------------------------------------------------------
# Water temperature and density along the vessel, from the 1D model (the CFD is incompressible at one density)
class Profile:
    """T, rho from out/loop1d.json (`vessel_profile`) by segment: cold in the inlet nozzle, downcomer, lower plenum and in the
    bypass annulus; chopped-cosine heating T(z) in the fuel zone; t_hot after the core (upper plenum, outlet nozzle)."""

    def __init__(self):
        if not os.path.exists(LOOP1D_PATH):
            raise SystemExit(f"{LOOP1D_PATH} missing: run model1d/.venv/bin/python model1d/loop1d.py first")
        with open(LOOP1D_PATH, encoding="utf-8") as fh:
            prof = json.load(fh).get("vessel_profile")
        if prof is None:
            raise SystemExit("out/loop1d.json has no vessel_profile: rerun model1d/loop1d.py")
        self.z = np.array(prof["z_m"])
        self.t = np.array(prof["t_c"])
        self.rho = np.array(prof["rho"])
        self.t_cold, self.rho_cold = prof["t_cold_c"], prof["rho_cold"]
        self.t_hot, self.rho_hot = prof["t_hot_c"], prof["rho_hot"]

    def at(self, pts, segments):
        """Return (temperature degC, density kg/m3) for (n, 3) points tagged with their segment names."""
        t = np.interp(pts[:, 2], self.z, self.t)
        rho = np.interp(pts[:, 2], self.z, self.rho)
        seg = np.array(segments)
        hot = np.isin(seg, ("upper_plenum", "outlet_nozzle"))
        in_fuel_path = (seg == "core") & (np.hypot(pts[:, 0], pts[:, 1]) < R_CORE)  # not the bypass annulus
        cold = ~(hot | in_fuel_path)  # inlet nozzle, downcomer, lower plenum, bypass
        return (np.where(hot, self.t_hot, np.where(cold, self.t_cold, t)),
                np.where(hot, self.rho_hot, np.where(cold, self.rho_cold, rho)))


PROFILE = Profile()


# ------------------------------------------------------------------------------------------------
# VTK XML PolyData reader (ascii or base64 binary arrays, as written by OpenFOAM)
def _array(da):
    dtype = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "u1"}[da.get("type")]
    text = (da.text or "").strip()
    if da.get("format") == "ascii":
        return np.array(text.split(), dtype=float if "f" in dtype else int)
    raw = base64.b64decode(text + "=" * (-len(text) % 4))  # 8-byte length header, then the data
    n_bytes = struct.unpack("<Q", raw[:8])[0]
    payload = raw[8:8 + n_bytes]
    return np.frombuffer(payload, dtype=dtype)


def read_vtk(path):
    """Return dict(points (n,3), lines [array of ids], polys [array of ids], data {name: array})."""
    root = ET.parse(path).getroot()
    piece = root.find(".//Piece")
    res = {"points": None, "lines": [], "polys": [], "data": {}}
    res["points"] = _array(piece.find("Points/DataArray")).reshape(-1, 3).astype(float)
    for tag, key in (("Lines", "lines"), ("Polys", "polys")):
        node = piece.find(tag)
        if node is None:
            continue
        arr = {da.get("Name"): _array(da) for da in node.findall("DataArray")}
        conn, off = arr["connectivity"].astype(int), arr["offsets"].astype(int)
        res[key] = [conn[o0:o1] for o0, o1 in zip(np.concatenate([[0], off[:-1]]), off)]
    pd = piece.find("PointData")
    if pd is not None:
        for da in pd.findall("DataArray"):
            a = _array(da).astype(float)
            nc = int(da.get("NumberOfComponents", "1"))
            res["data"][da.get("Name")] = a.reshape(-1, nc) if nc > 1 else a
    return res


def latest_dir(path):
    dirs = [d for d in glob.glob(os.path.join(path, "*")) if os.path.isdir(d)]
    return max(dirs, key=lambda d: float(os.path.basename(d)))


# ------------------------------------------------------------------------------------------------
# segment tagging
def nozzle_frame(az_deg):
    a = math.radians(az_deg)
    return np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])


def nozzle_coords(p, az_deg):
    er, et = nozzle_frame(az_deg)
    return float(p @ er), math.hypot(float(p @ et), float(p[2]))  # axial distance, lateral distance


def segment_of(p):
    """Segment name (spec/contracts.md) of a point inside the vessel domain."""
    r = math.hypot(p[0], p[1])
    z = p[2]
    # nozzles: any point outside the vessel cylinder, or inside an outlet bore across the barrel/downcomer
    best = None
    for kind, azs, rad in (("inlet_nozzle", INLETS, R_IN), ("outlet_nozzle", OUTLETS, R_OUT)):
        for az in azs:
            ax, lat = nozzle_coords(p, az)
            if ax > 0 and lat <= rad * 1.02 and (best is None or lat < best[0]):
                best = (lat, kind, ax)
    if best is not None:
        _, kind, ax = best
        if kind == "outlet_nozzle" and ax > R_BAR_I and r > R_BAR_I - 0.02:
            return "outlet_nozzle"
        if kind == "inlet_nozzle" and r > R_VES:
            return "inlet_nozzle"
    if r > R_VES:
        return "inlet_nozzle" if (best and best[1] == "inlet_nozzle") else "outlet_nozzle"
    if z < Z_BAR_BOT or (r < R_BAR_O and z < Z_C0):
        return "lower_plenum"
    if r > R_BAR_O:
        return "downcomer"
    if z < Z_C1:
        return "core"
    return "upper_plenum"


# ------------------------------------------------------------------------------------------------
def resample(points, vel):
    """Resample a raw track every STEP metres; returns arrays (pts, speed, time, temperature, segment).

    Speed: the CFD velocity is the volumetric one at the cold density (inlet = design flow / nozzle area), so the real speed is
    U * rho_cold / rho(T) with T from the 1D model (see Profile); in the fuel zone it is also divided by the porosity (interstitial).
    The time integrates ds / speed on the resampled line."""
    seg_len = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], seg_len > 1e-9])
    points, vel = points[keep], vel[keep]
    seg_len = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    n_out = max(int(math.floor(s[-1] / STEP)) + 1, 2)
    grid = np.minimum(np.arange(n_out) * STEP, s[-1])
    if s[-1] - grid[-1] > 1e-6:
        grid = np.append(grid, s[-1])
    pts = np.stack([np.interp(grid, s, points[:, k]) for k in range(3)], axis=1)
    u_cfd = np.interp(grid, s, np.linalg.norm(vel, axis=1))
    segs = [segment_of(q) for q in pts]
    temp, rho = PROFILE.at(pts, segs)
    speed = u_cfd * PROFILE.rho_cold / rho
    in_fuel = (np.hypot(pts[:, 0], pts[:, 1]) < R_CORE) & (pts[:, 2] > Z_C0) & (pts[:, 2] < Z_C1)
    speed = np.where(in_fuel, speed / POROSITY, speed)
    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(ds / np.maximum(0.5 * (speed[1:] + speed[:-1]), 1e-3))])
    return pts, speed, t, temp, segs


def exit_outlet(p):
    """1-based index of the outlet nozzle whose end plane the point p belongs to, else None."""
    for k, az in enumerate(OUTLETS):
        ax, lat = nozzle_coords(p, az)
        if ax > R_END - 0.12 and lat < R_OUT + 0.05:
            return k + 1
    return None


def segment_length_stats(lines, outlet=1):
    """Median path length (m) and median time (s) per segment over the inlet lines that exit through `outlet`."""
    per = {}
    for l in lines:
        if l["seed"] != "inlet_1" or l["exit_outlet"] != outlet:
            continue
        pts, seg, tt = np.array(l["points"]), l["segment"], l["time_s"]
        for i in range(1, len(seg)):
            d = per.setdefault(seg[i], {}).setdefault(id(l), [0.0, 0.0])
            d[0] += float(np.linalg.norm(pts[i] - pts[i - 1]))
            d[1] += tt[i] - tt[i - 1]
    return {name: {"median_length_m": float(np.median([v[0] for v in d.values()])),
                   "median_time_s": float(np.median([v[1] for v in d.values()])), "n_lines": len(d)}
            for name, d in per.items()}


def pick_hero(lines):
    """Inlet line that exits through outlet_1 and stays closest to the nozzle axes at both ends.

    Score = sqrt(start_offset^2 + end_offset^2), offsets measured laterally to the inlet_1 axis at the first point
    and to the outlet_1 axis at the last point. Returns (index, start_offset_m, end_offset_m)."""
    best = None
    for i, l in enumerate(lines):
        if l["seed"] != "inlet_1" or l["exit_outlet"] != 1:
            continue
        a = nozzle_coords(np.array(l["points"][0]), INLETS[0])[1]
        b = nozzle_coords(np.array(l["points"][-1]), OUTLETS[0])[1]
        score = math.hypot(a, b)
        if best is None or score < best[0]:
            best = (score, i, a, b)
    if best is None:
        raise SystemExit("no inlet line exits through outlet_1")
    return best[1], best[2], best[3]


def build_lines():
    import track
    with open(os.path.join(HERE, "seeds.json"), encoding="utf-8") as fh:
        seeds = json.load(fh)
    cells, vel = track.load_cells()
    lines, stats = [], {}
    for kind, name in (("inlet", "inlet_1"), ("core", "core")):
        results = track.track(seeds[kind], cells, vel)
        for k, (p, u, done) in enumerate(results):
            rp, rs, rt, rtemp, rseg = resample(p, u)
            lines.append({"seed": name, "seed_index": k, "reached_outlet": bool(done),
                          "exit_outlet": exit_outlet(rp[-1]) if done else None,
                          "points": np.round(rp, 4).tolist(), "speed": np.round(rs, 4).tolist(),
                          "time_s": np.round(rt, 4).tolist(), "temp_c": np.round(rtemp, 2).tolist(),
                          "segment": rseg})
        stats[kind] = {"seeds": len(seeds[kind])}
    return lines, stats


# ------------------------------------------------------------------------------------------------
def last_row(path):
    rows = [l.split() for l in open(path, encoding="ascii") if l.strip() and not l.startswith("#")]
    return [float(x) for x in rows[-1]]


def solver_summary():
    log = os.path.join(CASE, "log.simpleFoam")
    txt = open(log, encoding="ascii", errors="ignore").read()
    its = [int(x) for x in re.findall(r"^Time = (\d+)\s*$", txt, flags=re.M)]
    # results are those of the latest written time (the log may continue past it if the run was stopped)
    t_last = max(int(float(os.path.basename(d))) for d in glob.glob(os.path.join(CASE, "processor0", "[0-9]*")))
    its = [i for i in its if i <= t_last]
    last = txt.split(f"\nTime = {t_last}\n")[-1].split("\nTime = ")[0]
    txt = txt[:txt.find(f"\nTime = {t_last + 1}\n")] if f"\nTime = {t_last + 1}\n" in txt else txt
    res = {}
    for field, init in re.findall(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)", last):
        res[field] = float(init)
    converged = "SIMPLE solution converged" in txt
    m = re.search(r"SIMPLE solution converged in (\d+) iterations", txt)
    exec_t = re.findall(r"ExecutionTime = ([0-9.]+) s", txt)
    wall = re.findall(r"ClockTime = ([0-9.]+) s", txt)  # up to the latest written time
    return {"iterations": its[-1] if its else 0, "converged": converged, "converged_at": int(m.group(1)) if m else None,
            "residuals": res, "wall_s": float(wall[-1]) if wall else float("nan")}


def balance():
    out = {"flow": {}, "p": {}, "ptot": {}}
    for k in range(1, 5):
        for kind in ("inlet", "outlet"):
            name = f"{kind}_{k}"
            f = glob.glob(os.path.join(POST, f"flow_{name}", "0", "*.dat"))
            if f:
                out["flow"][name] = last_row(f[0])[1]
            f = glob.glob(os.path.join(POST, f"ptot_{name}", "*", "*.dat"))
            if f:
                row = last_row(sorted(f)[-1])
                out["ptot"][name] = row[1:]  # weightedAverage(pTotal), weightedAverage(p)
    return out


# ------------------------------------------------------------------------------------------------
# colour maps and slice images
CMAP = np.array([[48, 18, 59], [70, 107, 227], [40, 187, 236], [49, 241, 150], [160, 252, 60],
                 [237, 208, 58], [251, 128, 26], [200, 36, 4], [122, 4, 3]], dtype=float)


def colormap(x):
    x = np.clip(x, 0, 1) * (len(CMAP) - 1)
    i = np.minimum(x.astype(int), len(CMAP) - 2)
    f = (x - i)[..., None]
    return (CMAP[i] * (1 - f) + CMAP[i + 1] * f).astype(np.uint8)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def rasterize(vtk, coord_fn, extent, ppm, vmax):
    """Rasterize |U| of a triangulated cutting plane. coord_fn maps (n,3) points to (n,2) plane coordinates."""
    (x0, x1, y0, y1) = extent
    w, h = int((x1 - x0) * ppm), int((y1 - y0) * ppm)
    xy = coord_fn(vtk["points"])
    mag = np.linalg.norm(vtk["data"]["U"], axis=1)
    tris = []
    for poly in vtk["polys"]:
        for j in range(1, len(poly) - 1):
            tris.append((poly[0], poly[j], poly[j + 1]))
    tris = np.array(tris)
    px = (xy[:, 0] - x0) * ppm
    py = (y1 - xy[:, 1]) * ppm
    idimg = Image.new("I", (w, h), 0)
    d = ImageDraw.Draw(idimg)
    for n, t in enumerate(tris):
        d.polygon([(px[t[0]], py[t[0]]), (px[t[1]], py[t[1]]), (px[t[2]], py[t[2]])], fill=n + 1)
    ids = np.array(idimg)
    yy, xx = np.mgrid[0:h, 0:w]
    m = ids > 0
    t = tris[ids[m] - 1]
    a = np.stack([px[t[:, 0]], py[t[:, 0]]], 1)
    b = np.stack([px[t[:, 1]], py[t[:, 1]]], 1)
    c = np.stack([px[t[:, 2]], py[t[:, 2]]], 1)
    p = np.stack([xx[m] + 0.5, yy[m] + 0.5], 1)
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l1 = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / den
    l2 = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / den
    l1, l2 = np.clip(l1, 0, 1), np.clip(l2, 0, 1)
    l3 = np.clip(1 - l1 - l2, 0, 1)
    val = l1 * mag[t[:, 0]] + l2 * mag[t[:, 1]] + l3 * mag[t[:, 2]]
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    img[m] = colormap(val / vmax)
    return Image.fromarray(img)


def add_axes(img, extent, ppm, label_x, label_y, title, vmax, marks=()):
    pad_l, pad_t, pad_b, pad_r = 70, 70, 60, 120
    w, h = img.size
    canvas = Image.new("RGB", (w + pad_l + pad_r, h + pad_t + pad_b), (255, 255, 255))
    canvas.paste(img, (pad_l, pad_t))
    d = ImageDraw.Draw(canvas)
    f, fb = font(18), font(22)
    d.text((pad_l, 20), title, fill=(0, 0, 0), font=fb)
    x0, x1, y0, y1 = extent
    for xv in np.arange(math.ceil(x0), x1 + 1e-9, 1.0):
        px = pad_l + (xv - x0) * ppm
        d.line([(px, pad_t + h), (px, pad_t + h + 8)], fill=(0, 0, 0))
        d.text((px - 10, pad_t + h + 10), f"{xv:g}", fill=(0, 0, 0), font=f)
    for yv in np.arange(math.ceil(y0), y1 + 1e-9, 1.0):
        py = pad_t + (y1 - yv) * ppm
        d.line([(pad_l - 8, py), (pad_l, py)], fill=(0, 0, 0))
        d.text((8, py - 10), f"{yv:g}", fill=(0, 0, 0), font=f)
    d.text((pad_l + w // 2 - 40, pad_t + h + 32), label_x, fill=(0, 0, 0), font=f)
    d.text((8, 40), label_y, fill=(0, 0, 0), font=f)
    for (xv, yv, txt) in marks:
        d.text((pad_l + (xv - x0) * ppm, pad_t + (y1 - yv) * ppm), txt, fill=(255, 255, 255), font=f)
    # colour bar
    bx, by, bh = pad_l + w + 25, pad_t, min(h, 400)
    bar = colormap(np.linspace(1, 0, bh))[:, None, :].repeat(24, axis=1)
    canvas.paste(Image.fromarray(bar), (bx, by))
    for fr in np.linspace(0, 1, 6):
        yb = by + (1 - fr) * bh
        d.line([(bx + 24, yb), (bx + 30, yb)], fill=(0, 0, 0))
        d.text((bx + 34, yb - 10), f"{fr * vmax:.0f}", fill=(0, 0, 0), font=f)
    d.text((bx - 4, by - 26), "|U| m/s", fill=(0, 0, 0), font=f)
    return canvas


def overview(lines):
    """Quick look at the tracked lines: side view (x, z) and top view (x, y), coloured by segment."""
    palette = {"inlet_nozzle": (230, 120, 20), "downcomer": (30, 90, 200), "lower_plenum": (120, 60, 160),
               "core": (200, 30, 30), "upper_plenum": (20, 150, 90), "outlet_nozzle": (0, 0, 0)}
    ppm = 120
    w, h = int(6.4 * ppm), int(9.4 * ppm)
    img = Image.new("RGB", (w * 2 + 20, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for l in lines:
        pts = np.array(l["points"])
        for i in range(1, len(pts)):
            col = palette.get(l["segment"][i], (128, 128, 128))
            for off, (a, b) in ((0, (0, 2)), (w + 20, (0, 1))):
                ya = h - (pts[i - 1][b] + 8.2) * ppm if b == 2 else h / 2 - pts[i - 1][b] * ppm * 0.7
                yb = h - (pts[i][b] + 8.2) * ppm if b == 2 else h / 2 - pts[i][b] * ppm * 0.7
                d.line([(off + (pts[i - 1][a] + 3.2) * ppm, ya), (off + (pts[i][a] + 3.2) * ppm, yb)], fill=col, width=1)
    img.save(os.path.join(OUT, "lines_overview.png"))


def slices():
    files = {os.path.basename(p).split("_")[0] if False else os.path.basename(p): p
             for p in glob.glob(os.path.join(latest_dir(os.path.join(POST, "slices")), "*.vtp"))}
    def find(key):
        for name, path in files.items():
            if key in name:
                return path
        raise SystemExit(f"slice {key} not found in {list(files)}")
    ppm = 140
    z_lo, z_hi = G("vessel.bottom_head_center_z") - R_VES - 0.1, G("internals.upper_support_plate_z0") + 0.1
    imgs = []
    for key, az in (("vert_inlet", INLETS[0]), ("vert_outlet", OUTLETS[0])):
        vtk = read_vtk(find(key))
        er, _ = nozzle_frame(az)
        extent = (-3.05, 3.05, z_lo, z_hi)
        imgs.append((key, rasterize(vtk, lambda P, er=er: np.stack([P @ er, P[:, 2]], 1), extent, ppm, 16.0), az, extent, vtk))
    vmax = 16.0
    # two vertical panels side by side in one PNG
    panels = []
    for key, im, az, extent, _ in imgs:
        title = f"|U| on the vertical plane at azimuth {az:g} deg (+) / {az + 180:g} deg (-): " + ("inlet nozzles" if key == "vert_inlet" else "outlet nozzles")
        panels.append(add_axes(im, extent, ppm, "distance along azimuth (m)", "z (m)", title, vmax))
    w = sum(p.size[0] for p in panels)
    sheet = Image.new("RGB", (w, panels[0].size[1]), (255, 255, 255))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0)); x += p.size[0]
    sheet.save(os.path.join(OUT, "slice_vertical.png"))
    # horizontal plane at mid-core height
    vtk = read_vtk(find("horiz_mid"))
    extent = (-2.4, 2.4, -2.4, 2.4)
    im = rasterize(vtk, lambda P: P[:, :2], extent, 160, 8.0)
    z_mid = 0.5 * (Z_C0 + Z_C1)
    add_axes(im, extent, 160, "x (m)", "y (m)", f"|U| on the horizontal plane z = {z_mid:.2f} m (downcomer ring, core inside)", 8.0).save(
        os.path.join(OUT, "slice_horizontal.png"))


# ------------------------------------------------------------------------------------------------
def main():
    quality = sys.argv[1] if len(sys.argv) > 1 else "fine"
    os.makedirs(OUT, exist_ok=True)
    lines, stats = build_lines()
    hero, hero_start, hero_end = pick_hero(lines)
    seg_stats = segment_length_stats(lines, 1)
    with open(os.path.join(OUT, "streamlines.json"), "w", encoding="utf-8") as fh:
        json.dump({"frame": "geometry.json", "porosity_core": POROSITY, "hero_index": hero,
                   "hero_offsets_m": {"start_from_inlet_axis": round(hero_start, 4), "end_from_outlet_axis": round(hero_end, 4)},
                   "speed_note": "speed and time_s are real values: CFD velocity (cold density) x rho_cold / rho(T(z)) from out/loop1d.json, "
                                 "interstitial in the fuel zone (porosity_core)",
                   "outlet_1_segment_stats": seg_stats, "lines": lines}, fh)
    slices()
    overview(lines)
    sol = solver_summary()
    bal = balance()
    t_end = [l["time_s"][-1] for l in lines if l["seed"] == "inlet_1" and l["reached_outlet"]]
    n_in = len([l for l in lines if l["seed"] == "inlet_1"])
    n_ok = len(t_end)
    frac = n_ok / max(n_in, 1)
    core_ok = [l for l in lines if l["seed"] == "core"]
    core_frac = sum(l["reached_outlet"] for l in core_ok) / max(len(core_ok), 1)
    q_in = -sum(v for k, v in bal["flow"].items() if k.startswith("inlet"))
    q_out = sum(v for k, v in bal["flow"].items() if k.startswith("outlet"))
    pt_in = np.mean([v[0] for k, v in bal["ptot"].items() if k.startswith("inlet")])
    pt_out = np.mean([v[0] for k, v in bal["ptot"].items() if k.startswith("outlet")])
    ps_in = np.mean([v[1] for k, v in bal["ptot"].items() if k.startswith("inlet")])
    ps_out = np.mean([v[1] for k, v in bal["ptot"].items() if k.startswith("outlet")])
    dp_tot, dp_stat = RHO * (pt_in - pt_out), RHO * (ps_in - ps_out)
    dp_ref = G("thermal_hydraulics.dp_vessel")
    ncell = None
    chk = os.path.join(CASE, "log.checkMesh")
    if os.path.exists(chk):
        m = re.search(r"cells:\s+(\d+)", open(chk, encoding="ascii", errors="ignore").read())
        ncell = int(m.group(1)) if m else None
    lines_md = [
        f"# CFD summary ({quality} mesh)", "",
        f"- Mesh: {ncell} cells, water rho = {RHO:.1f} kg/m3, nu = {PRM['computed']['nu']['v']:.3e} m2/s",
        f"- Solver: simpleFoam, k-omega SST, {sol['iterations']} iterations, wall time {sol['wall_s'] / 60:.1f} min, "
        + ("converged to the residual controls" if sol["converged"] else "stopped at the iteration limit (residual controls not reached)"),
        "- Last initial residuals: " + ", ".join(f"{k} {v:.1e}" for k, v in sol["residuals"].items()),
        "", "## Mass balance",
        f"- Inlet flow {q_in:.3f} m3/s, outlet flow {q_out:.3f} m3/s, imbalance {100 * (q_out - q_in) / q_in:+.3f} %",
        "- Per nozzle (m3/s): " + ", ".join(f"{k} {abs(v):.3f}" for k, v in sorted(bal['flow'].items())),
        "", "## Pressure drop inlets to outlets",
        f"- Total pressure drop {dp_tot / 1e3:.0f} kPa, static {dp_stat / 1e3:.0f} kPa, reference dp_vessel {dp_ref / 1e3:.0f} kPa "
        f"(core zone alone set to {PRM['computed']['core_dp_target']['v'] / 1e3:.0f} kPa = {100 * PRM['core_dp_share']['v']:.0f} % of dp_vessel)",
        "", "## Streamlines",
        f"- Seeds from the loop 1 inlet nozzle (on its end plane, r = {R_END} m, where cold_leg ends): {n_in}; reaching an outlet: {n_ok} ({100 * frac:.0f} %)",
        f"- Seeds at the core inlet plane: {len(core_ok)}; reaching an outlet: {100 * core_frac:.0f} %",
    ]
    o1 = [l for l in lines if l["seed"] == "inlet_1" and l["exit_outlet"] == 1]
    t_o1 = [l["time_s"][-1] for l in o1]
    if t_end:
        lines_md.append(f"- Residence time inlet nozzle to outlet nozzle, all inlet lines that reach an outlet (s): median {np.median(t_end):.2f}, "
                        f"min {np.min(t_end):.2f}, max {np.max(t_end):.2f}")
        lines_md.append(f"- Lines exiting through outlet_1 (loop 1 outlet): {len(o1)}; time median {np.median(t_o1):.2f} s, min {np.min(t_o1):.2f}, max {np.max(t_o1):.2f}")
        lines_md.append("- Median length (m) and time (s) per segment, outlet_1 lines: " + ", ".join(
            f"{k} {v['median_length_m']:.2f} m / {v['median_time_s']:.2f} s" for k, v in seg_stats.items()))
        lines_md.append(f"- Hero line (the molecule): `hero_index` = {hero}, exits through outlet_1, offset from the inlet nozzle axis at the start "
                        f"{hero_start:.3f} m, from the outlet nozzle axis at the end {hero_end:.3f} m "
                        f"(nozzle radii {R_IN:.3f} and {R_OUT:.3f} m)")
    tc = [l["time_s"][-1] for l in core_ok if l["reached_outlet"]]
    if tc:
        lines_md.append(f"- Time from core inlet plane to outlet (s): median {np.median(tc):.2f}, min {np.min(tc):.2f}, max {np.max(tc):.2f}")
    prof = PROFILE
    lines_md += [
        "", "## Density correction of the speeds and times",
        f"- The CFD is incompressible at one density: its velocity is the volumetric one at the cold density (inlet speed = design flow {G('thermal_hydraulics.volumetric_flow_loop_design')} m3/s "
        f"/ nozzle area, rho_cold = {prof.rho_cold:.1f} kg/m3 at {prof.t_cold:.1f} degC).",
        f"- `speed` and `time_s` in streamlines.json are corrected by rho_cold / rho(T), with T from the 1D model (`vessel_profile` in out/loop1d.json): "
        f"cold in the inlet nozzle, downcomer, lower plenum and bypass annulus, chopped-cosine heating in the fuel zone (up to {prof.t[-1]:.1f} degC at the core exit), "
        f"t_hot = {prof.t_hot:.1f} degC (rho {prof.rho_hot:.1f}) after the core (upper plenum, outlet nozzle). Speeds on the hot side are higher by up to {100 * (prof.rho_cold / prof.rho_hot - 1):.0f} %. "
        f"`temp_c` gives the temperature used at each point.",
        f"- In the fuel zone the speed is also interstitial: divided by the core porosity {POROSITY:.3f} (derived: core flow area / equivalent core section, same data as model1d).",
        "", "## Convergence and what it means for the lines",
        "- The run was stopped at iteration 1500: the residual controls (U 1e-5, p 1e-4) were not reached. "
        f"Initial residuals at the last iteration: {', '.join(f'{k} {v:.1e}' for k, v in sol['residuals'].items())}; "
        "the U residual stalled at about 2e-2.",
        "- Cause: the lower plenum is unsteady (the impinging jets and their swirl) and no lower internals (flow skirt, lower support plate, columns) are modelled, so the steady solver keeps oscillating there.",
        "- Meaning: the mass balance, the pressure drop and the large-scale pattern (downcomer, core, upper plenum) are stable, but the detail of the paths in the lower plenum is not converged. "
        "The lines are one plausible snapshot of the mean flow there: the exact azimuth where a line enters the core, and its time in the lower plenum, "
        "are uncertain (the median lengths per segment are much less sensitive than a single line).",
        "", "## Files", "- out/cfd/streamlines.json", "- out/cfd/slice_vertical.png (left: inlet nozzle plane, right: outlet nozzle plane)",
        "- out/cfd/slice_horizontal.png", "- out/cfd/lines_overview.png"]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines_md) + "\n")
    print("\n".join(lines_md))


if __name__ == "__main__":
    main()
