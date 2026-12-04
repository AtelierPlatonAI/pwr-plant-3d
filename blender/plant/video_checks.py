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
    floored at 0.02 molecule diameters per frame (a hero that holds has no speed to compare with). Returns (ratio, n neighbours, straightness) or (None, 0, 1)."""
    common, a, b = np.intersect1d(idx1, idx2, return_indices=True)
    if len(common) == 0:
        return None, 0, 1.0
    vh = np.asarray(hero2, float) - np.asarray(hero1, float)
    nh = np.linalg.norm(vh)
    if tangent is not None:
        u = np.asarray(tangent, float)
    elif nh > 1e-12:
        u = vh / nh
    else:
        return None, 0, 1.0
    d = np.linalg.norm(P1[a] - hero1, axis=1)
    sel = d < 4.0 * diam                                   # the spec: within 4 hero diameters
    if tan_c is not None and tangent is not None:          # only the molecules of the same stream (another leg of the pipe network may pass close to the hero)
        sel &= (np.asarray(tan_c)[a] @ np.asarray(tangent, float)) > 0.9
    if sel.sum() < n_min:
        return None, int(sel.sum()), 1.0
    v = P2[b][sel] - P1[a][sel]
    straight = 1.0       # smallest cosine between the flow direction of a neighbour (and of the hero step) and the hero tangent: below 0.98 the track bends within 4 diameters
    if tan_c is not None and tangent is not None:
        straight = min(float((np.asarray(tan_c)[a][sel] @ np.asarray(tangent, float)).min()), float(vh @ np.asarray(tangent, float)) / max(nh, 1e-12))
    return float(np.linalg.norm(np.median(v, axis=0) - vh) / max(nh, 0.02 * diam)), int(sel.sum()), straight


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


# ---------------------------------------------------------------------------
# Report out/video/v3_checks.md
# ---------------------------------------------------------------------------
def _load(name):
    p = os.path.join(VID, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def report():
    sys.argv = [sys.argv[0], "--quiet"]
    sys.path.insert(0, HERE)
    import video_plan as V
    import flow as FL
    pl = json.load(open(os.path.join(VID, "plan.json")))
    frames, shots = pl["frames"], pl["meta"]["shots"]
    met = V.shot_metrics(pl)
    chk, subj, walls = _load("v3_checks.json"), _load("v3_subjects.json"), _load("cam_walls.json").get("shots", {})
    r3, cuts = r3_series(frames, shots)
    # hand-built close-ups have a fixed world size (relay, boiling, subchannel): not in the frame series
    fixed = {}
    for nm, which in (("relay1", 1), ("relay2", 2), ("boil", 3)):
        fixed[nm] = FL.flow_layout(which, V.TR)["R"]
    fixed["sub"] = FL.SUB_R
    L = ["# Film v3: checks", "",
         f"Plan: {V.T_TOTAL:.1f} s, {V.N_FRAMES} frames at {V.FPS} fps, {len(V.SHOTS)} shots. Generated by blender/plant/video_checks.py from the plan, "
         "`animate.py --v3-checks`, `--subjects`, `--walls`.", "",
         "How each value is measured:", "",
         "- **R1** (hero vs crowd speed): 14 frame pairs per shot with a crowd. Difference of the vector (hero step) and the component-wise median step of the crowd "
         "molecules of the same stream (tangent within 25 degrees) within 4 hero diameters, thermal jiggle removed, divided by the hero step (floored at 0.02 diameters per frame). "
         "`n/a`: fewer than 2 molecules of the same stream within 4 diameters in every sampled pair (the crowd is sparse there). Pairs where the track bends within 4 diameters (a neighbour or the hero step turns by more than 11 degrees from the hero tangent: elbows, the swirl of the separators) are listed apart as `+ bend worst (count)`: there the lanes of the crowd and the hero turn at different moments.",
         "- **R2** (crowd outside its volume): positions of the molecules actually drawn in the same 14 frames. Track crowds: radius table (distance to the axis + molecule extent <= inner radius), "
         "the ray cast version of v2 stays in `crowd_check.json` (key stills). Relay and boiling close-ups: inside the inner wall of the cut tube for the inner crowd, outside every tube footprint "
         "and in front of the cut plane for the outer crowd. Condenser steam: inside the shell box, above the bundle. Fill film: inside the sheet footprint.",
         "- **R3** (world size): largest per-frame |dR|/R inside the shot from `fx.R` (track shots), and the ratio R(first frame) / R(last frame of the previous shot) at every cut between two track shots. "
         "Hand-built close-ups have a constant world size (listed below the table).",
         "- **R8** (subject covered): fraction of the projection of the subject (equipment of the caption) or of 17 rays on the hero disc that meets a visible foreground object first, "
         "worst over every 6th frame of the shot (ghosted parts and thin transparent details ignored). `-`: hand-built close-up, nothing in front by construction (seen on the strips).",
         "- Camera: planner values (position speed / distance, rotation, lens change, hero on-screen speed) and the wall ray casts of `--walls`.", ""]
    L += ["| shot | scale | t (s) | R1 worst (median, frames) | R2 outside / checked | R3 max step per frame | R8 worst covered | pos ratio (/s) | rot (deg/s) | lens (%/s) | hero (fh/s) / limit | walls (max / total) | hero visible (%) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    worst = dict(r1=(0, ""), r2=0, r3=(0, ""), r8=(0, ""), pos=0, rot=0, lens=0, B=0, C=0)
    for s in V.SHOTS:
        nm = s["name"]
        m, c, w = met[nm], chk.get(nm), walls.get(nm, {})
        if c:
            r1 = "n/a" if c.get("r1_worst") is None else f"{c['r1_worst']:.2f} ({c['r1_median']:.2f}, {c['r1_measured']})"
            if c.get("r1_bend"):
                r1 += f" + bend {c['r1_bend_worst']:.2f} ({c['r1_bend']})"
            r2 = f"{c['r2_out']} / {c['crowd']}"
            worst["r2"] += c["r2_out"]
            if c.get("r1_worst") is not None and c["r1_worst"] > worst["r1"][0]:
                worst["r1"] = (c["r1_worst"], nm)
        else:
            r1 = r2 = "-"
        r3s = f"{r3[nm][2] * 100:.2f} %" if nm in r3 else ("constant" if nm in fixed else "-")
        if nm in r3 and r3[nm][2] > worst["r3"][0]:
            worst["r3"] = (r3[nm][2], nm)
        sj = subj.get(nm)
        r8 = "-" if sj is None else f"{sj['worst'] * 100:.1f} %"
        if sj is not None and sj["worst"] > worst["r8"][0]:
            worst["r8"] = (sj["worst"], nm)
        lim = {"C": 0.15, "B": 0.30}.get(s["scale"])
        hero = f"{m['hero_fh']:.3f} / {lim:.2f}" if lim else f"{m['hero_fh']:.3f} / -"
        wc = f"{w.get('max_cross', 'n/a')} / {w.get('total_cross', 'n/a')}"
        vis = w.get("visible_pct", m["vis"])
        vis_s = "-" if vis is None else f"{vis:.0f}"
        L.append(f"| {nm} | {s['scale']} | {s['t0']:.1f} to {s['t1']:.1f} | {r1} | {r2} | {r3s} | {r8} | {m['pos_ratio']:.2f} | {m['rot']:.1f} | {m['lens']:.1f} | {hero} | {wc} | {vis_s} |")
        worst["pos"], worst["rot"], worst["lens"] = max(worst["pos"], m["pos_ratio"]), max(worst["rot"], m["rot"]), max(worst["lens"], m["lens"])
        if lim:
            worst[s["scale"]] = max(worst[s["scale"]], m["hero_fh"])
    L += ["", "## Worst values", "",
          f"- R1: {worst['r1'][0]:.2f} ({worst['r1'][1]}), limit 0.15 plus the jiggle.",
          f"- R2: {worst['r2']} molecules outside their volume in the sampled frames (must be 0).",
          f"- R3: {worst['r3'][0] * 100:.2f} % per frame ({worst['r3'][1]}), limit 2 %.",
          f"- R8: {worst['r8'][0] * 100:.1f} % ({worst['r8'][1]}), limit 10 %.",
          f"- Camera: position {worst['pos']:.2f}/s (limit 0.35), rotation {worst['rot']:.1f} deg/s (limit 20), lens {worst['lens']:.1f} %/s (limit 15), "
          f"hero speed B {worst['B']:.3f}, C {worst['C']:.3f} fh/s (limits 0.30, 0.15).", ""]
    L += ["## World size of the molecule (R3)", "", "Hand-built close-ups (constant oxygen radius, m): " + ", ".join(f"{k} {v:.4f}" for k, v in fixed.items()) + ".", ""]
    L += ["Steps at the cuts between two shots with a size series (ratio first frame / last frame of the previous shot):", ""]
    L += [f"- {a} to {b}: x{r:.2f}" for a, b, r in cuts if abs(math.log(r)) > 0.02] or ["- none above 2 %"]
    mx = {h: float(np.max(np.abs(np.diff(V.R_SERIES[h])) / np.asarray(V.R_SERIES[h])[1:])) for h in V.R_SERIES}
    L += ["", "Largest per-frame step of the world size series of each molecule over the whole film (continuous across the shots in between): " +
          ", ".join(f"{h} {v * 100:.2f} %" for h, v in mx.items()) + ".",
          "The ratios above span the shots in between (hand-built close-ups, other heroes) and a change of circuit: no jump inside a shot or at a camera cut of the same molecule."]
    L += ["", "The mm to m scale changes (subchannel, relay and boiling close-ups against the pipe shots) are cuts between different scales: reported here, not smoothed.", ""]
    fill2_vh = next(fr_["fx"]["vh"] for fr_ in frames if fr_.get("shot") == "fill2" and "vh" in fr_["fx"])
    L += ["## Symbolic choices of the round 4 close-ups", "",
          f"- Condenser tube ends: {FL.COND_SYM_OD * 1000:.0f} mm outer diameter drawn (the real tubes are 25.4 mm, 10 000 per bank): {len(FL.condenser_lattice(FL.COND_SYM_OD)[0])} ends per bank "
          "on the real bank footprint, steel rim and teal water disc, cut at the cut plane. Shell interior drawn dark matt.",
          f"- Fill: one flat sheet seen from the side in cut (the near clip plane is the cut, {FL.FILL_CUT} m in front of the hero), flutes not resolved; the gap to the next sheet "
          f"is drawn {FL.FILL_GAP} m wide so that the air arrows read; the film is one layer of molecules (R3 size) sliding at the film speed; the hero moves {FL.FILL_DETACH} m "
          f"sideways into the gap when it evaporates. The air is drawn as three soft arrows rising at {FL.FILL_AIR_V} m/s, the hero's own screen speed in the air (measured in the plan: "
          f"{fill2_vh:.3f} m/s). R1 does not apply to fill2 (no crowd moves with the hero, the arrows are not molecules).", ""]
    open(os.path.join(VID, "v3_checks.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(VID, "v3_checks.md"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
