"""Film v3 checks (spec section 0 and review package). Pure numpy helpers used by animate.py --v3-checks and the report writer.

    R1  on-screen velocity of the hero vs the median velocity of the crowd within 4 hero diameters (flow part only, the thermal jiggle is removed)
    R2  crowd molecules outside the fluid volume of their pipe or equipment (must be 0)
    R3  world size of the molecule: largest per-frame step |dR| / R over a shot, and the steps at the cuts
    R8  worst fraction of the subject covered by a foreground object (v3_subjects.json)

    python3 video_checks.py report        writes out/video/v3_checks.md from out/video/v3_checks.json, v3_subjects.json, the plan and cam_walls.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VID = os.path.join(ROOT, "out", "video")
H2O_EXT = 2.19


def r1_ratio(P1, idx1, P2, idx2, hero1, hero2, diam, n_min=2, tangent=None, tan_c=None):
    """Relative difference between the median flow velocity of the crowd near the hero and the hero velocity (components along the flow
    direction, here the vector difference). P1, P2: crowd centres (jiggle removed) at two consecutive frames, idx: identity of every molecule. The denominator is the hero speed,
    floored at 0.02 molecule diameters per frame (a hero that holds has no speed to compare with). Returns (ratio, n neighbours) or (None, 0)."""
    common, a, b = np.intersect1d(idx1, idx2, return_indices=True)
    if len(common) == 0:
        return None, 0
    vh = np.asarray(hero2, float) - np.asarray(hero1, float)
    nh = np.linalg.norm(vh)
    if tangent is not None:
        u = np.asarray(tangent, float)
    elif nh > 1e-12:
        u = vh / nh
    else:
        return None, 0
    d = np.linalg.norm(P1[a] - hero1, axis=1)
    sel = d < 4.0 * diam                                   # the spec: within 4 hero diameters
    if tan_c is not None and tangent is not None:          # only the molecules of the same stream (another leg of the pipe network may pass close to the hero)
        sel &= (np.asarray(tan_c)[a] @ np.asarray(tangent, float)) > 0.9
    if sel.sum() < n_min:
        return None, int(sel.sum())
    v = P2[b][sel] - P1[a][sel]
    return float(np.linalg.norm(np.median(v, axis=0) - vh) / max(nh, 0.02 * diam)), int(sel.sum())


def r2_relay(lay, cent, P, keep, ext):
    """Molecules of the cut-plane scenes outside their volume. P (n, 3), keep (n,) mask of the drawn ones. Inside crowd: inside the inner wall;
    outside crowd: outside the footprint of every tube and in front of the cut plane (n > 0)."""
    Q = P[keep] - lay["base"]
    w, n = Q @ lay["w"], Q @ lay["n"]
    return w, n


def count_outside_inside(lay, P, keep, ext):
    w, n = r2_relay(lay, None, P, keep, ext)
    return int(np.sum(np.hypot(w, n) + ext > lay["r_i"] + 1e-9)) if len(w) else 0


def count_outside_outside(lay, cent, P, keep, ext):
    w, n = r2_relay(lay, cent, P, keep, ext)
    if not len(w):
        return 0
    bad = n < 0.0
    for c in cent:
        bad |= np.hypot(w - c[0], n - c[1]) < lay["r_o"] + 0.9 * ext
    return int(bad.sum())


def r3_series(frames, shots):
    """Per shot: (R min, R max, max |dR|/R per frame) and per cut: R ratio between the last frame of a shot and the first of the next."""
    per, prev = {}, None
    cuts = []
    for sh in shots:
        a, b = int(round(sh["t0"] * 30)), min(int(round(sh["t1"] * 30)), len(frames))
        Rs = []
        for f in range(a, b):
            fx = frames[f].get("fx") or {}
            Rs.append(fx.get("R"))
        Rs = [r for r in Rs if r]
        if len(Rs) > 1:
            Rs = np.array(Rs, float)
            per[sh["name"]] = (float(Rs.min()), float(Rs.max()), float(np.max(np.abs(np.diff(Rs)) / Rs[1:])))
            if prev is not None:
                cuts.append((prev[0], sh["name"], float(Rs[0] / prev[1])))
            prev = (sh["name"], float(Rs[-1]))
        elif len(Rs) == 1:
            per[sh["name"]] = (float(Rs[0]), float(Rs[0]), 0.0)
    return per, cuts


def fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"
