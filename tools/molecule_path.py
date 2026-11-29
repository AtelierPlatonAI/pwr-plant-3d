"""Assemble the full path of one water molecule around loop 1 -> out/molecule_path.json.

Inputs: out/loop1d.json (timing outside the vessel), out/loop_paths.json (centerlines outside the vessel),
out/cfd/streamlines.json (CFD lines inside the vessel). Contract: spec/story.md.
Usage: python3 tools/molecule_path.py [--hero INDEX]
"""
import bisect
import json
import math
import os
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pwr.geom import G  # noqa: E402

OUT = os.path.join(ROOT, "out")
VESSEL_SEGS = ["inlet_nozzle", "downcomer", "lower_plenum", "core", "upper_plenum", "outlet_nozzle"]
BLEND_M = 1.0          # length over which the pipe centerline is shifted to meet the CFD line
DT = 0.02
TEXT = {
    "n16_birth": "Un neutron rapide transforme son oxygène en azote 16",
    "n16_decay": "L'azote 16 redevient oxygène et émet un rayon gamma",
}


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as fh:
        return json.load(fh)


def arclen(pts):
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def interp_polyline(pts, s_query):
    s = arclen(pts)
    s_query = np.clip(s_query, 0, s[-1])
    return np.stack([np.interp(s_query, s, pts[:, k]) for k in range(3)], axis=1)


def pick_hero(lines, forced=None):
    cands = [i for i, l in enumerate(lines) if l["seed"].startswith("inlet") and l.get("exit_outlet") == 1]
    med = statistics.median(lines[i]["time_s"][-1] for i in cands)
    cold_end = np.array(load("loop_paths.json")["segments"]["cold_leg"][-1])
    hot_start = np.array(load("loop_paths.json")["segments"]["hot_leg"][0])

    def score(i):
        l = lines[i]
        off_in = np.linalg.norm(np.array(l["points"][0]) - cold_end)
        off_out = np.linalg.norm(np.array(l["points"][-1]) - hot_start)
        return abs(l["time_s"][-1] - med) / med + (off_in + off_out) / 0.5, off_in, off_out

    ranked = sorted(cands, key=lambda i: score(i)[0])
    for i in ranked[:5]:
        sc, a, b = score(i)
        print(f"  candidate {i:3d}: vessel time {lines[i]['time_s'][-1]:.2f} s (median {med:.2f}), "
              f"offsets in {a:.2f} m out {b:.2f} m, score {sc:.2f}")
    hero = forced if forced is not None else ranked[0]
    return hero, med


def main():
    forced = int(sys.argv[sys.argv.index("--hero") + 1]) if "--hero" in sys.argv else None
    l1d, paths, cfd = load("loop1d.json"), load("loop_paths.json")["segments"], load("cfd/streamlines.json")
    seg1d = {s["name"]: s for s in l1d["segments"]}
    order = [s["name"] for s in l1d["segments"]]
    hero_i, med = pick_hero(cfd["lines"], forced)
    hero = cfd["lines"][hero_i]
    print(f"hero line {hero_i}: {hero['time_s'][-1]:.2f} s in the vessel")

    # 1D molecule samples: s_frac(t) per segment (keeps the real velocity profile)
    samples1d = l1d["molecule"]["samples"]

    def s_frac_curve(seg_idx):
        rows = [r for r in samples1d if r[1] == seg_idx]
        s0 = seg1d[order[seg_idx]]
        t = [s0["t_enter_s"]] + [r[0] for r in rows] + [s0["t_exit_s"]]
        f = [0.0] + [r[2] for r in rows] + [1.0]
        temp = [s0["t_in_c"]] + [r[3] for r in rows] + [s0["t_out_c"]]
        return np.array(t) - s0["t_enter_s"], np.array(f), np.array(temp)

    hero_pts = np.array(hero["points"])
    cold = np.array(paths["cold_leg"], dtype=float)
    hot = np.array(paths["hot_leg"], dtype=float)
    # Shift pipe ends smoothly so they meet the CFD line (offset stays inside the pipe bore)
    for arr, target, at_end in ((cold, hero_pts[0], True), (hot, hero_pts[-1], False)):
        s = arclen(arr)
        w = np.clip((s - (s[-1] - BLEND_M)) / BLEND_M, 0, 1) if at_end else np.clip(1 - s / BLEND_M, 0, 1)
        w = w * w * (3 - 2 * w)
        delta = target - (arr[-1] if at_end else arr[0])
        arr += w[:, None] * delta[None, :]
    paths = dict(paths, cold_leg=cold.tolist(), hot_leg=hot.tolist())

    dense_t, dense_p, dense_T, dense_seg = [], [], [], []
    seg_out = []
    t_now = 0.0
    vessel_done = False
    for idx, name in enumerate(order):
        if name in VESSEL_SEGS:
            if vessel_done:
                continue
            vessel_done = True
            ht = np.array(hero["time_s"])
            temps = hero.get("temp_c")
            for k, seg_name in enumerate(hero["segment"]):
                dense_t.append(t_now + ht[k])
                dense_p.append(hero_pts[k])
                dense_T.append(temps[k] if temps else seg1d[seg_name]["t_in_c"])
                dense_seg.append(order.index(seg_name))
            for seg_name in VESSEL_SEGS:
                ks = [k for k, s in enumerate(hero["segment"]) if s == seg_name]
                seg_out.append({"name": seg_name, "label_fr": seg1d[seg_name]["label_fr"],
                                "t_enter_s": round(t_now + ht[ks[0]], 3), "t_exit_s": round(t_now + ht[ks[-1]], 3)})
            t_now += ht[-1]
            continue
        pts = np.array(paths[name], dtype=float)
        L = arclen(pts)[-1]
        tt, ff, temp = s_frac_curve(idx)
        fine_t = np.arange(0.0, tt[-1], DT / 4)
        fine_f = np.interp(fine_t, tt, ff)
        pos = interp_polyline(pts, fine_f * L)
        for k in range(len(fine_t)):
            dense_t.append(t_now + fine_t[k])
            dense_p.append(pos[k])
            dense_T.append(float(np.interp(fine_t[k], tt, temp)))
            dense_seg.append(idx)
        seg_out.append({"name": name, "label_fr": seg1d[name]["label_fr"],
                        "t_enter_s": round(t_now, 3), "t_exit_s": round(t_now + tt[-1], 3)})
        t_now += tt[-1]
    loop_time = t_now
    seg_out.sort(key=lambda s: s["t_enter_s"])

    dense_t = np.array(dense_t)
    keep = np.concatenate([[True], np.diff(dense_t) > 1e-6])
    dense_t, dense_p = dense_t[keep], np.array(dense_p)[keep]
    dense_T, dense_seg = np.array(dense_T)[keep], np.array(dense_seg)[keep]

    # N-16: birth in the upper part of the core, decay at 40 % of the U-tube (one possible fate)
    core = G("core.active_bottom_z"), G("core.active_height")
    z_birth = core[0] + 0.65 * core[1]
    core_idx = order.index("core")
    i_b = next(i for i in range(len(dense_t)) if dense_seg[i] == core_idx and dense_p[i][2] >= z_birth)
    t_birth = float(dense_t[i_b])
    tube = next(s for s in seg_out if s["name"] == "sg_tubes")
    t_decay = tube["t_enter_s"] + 0.4 * (tube["t_exit_s"] - tube["t_enter_s"])
    events = [{"name": "n16_birth", "t_s": round(t_birth, 3), "label_fr": TEXT["n16_birth"]},
              {"name": "n16_decay", "t_s": round(t_decay, 3), "label_fr": TEXT["n16_decay"]}]

    out_t = np.arange(0.0, loop_time, DT)
    samples = []
    for t in out_t:
        j = min(bisect.bisect_right(dense_t, t), len(dense_t) - 1)
        i = max(j - 1, 0)
        w = 0.0 if dense_t[j] == dense_t[i] else (t - dense_t[i]) / (dense_t[j] - dense_t[i])
        p = dense_p[i] + w * (dense_p[j] - dense_p[i])
        T = dense_T[i] + w * (dense_T[j] - dense_T[i])
        state = 1 if t_birth <= t < t_decay else 0
        samples.append([round(float(t), 3), *[round(float(v), 4) for v in p], round(float(T), 2), 0.0,
                        int(dense_seg[i]), state])
    for k in range(len(samples)):
        a, b = samples[max(k - 1, 0)], samples[min(k + 1, len(samples) - 1)]
        dt = b[0] - a[0]
        samples[k][5] = round(math.dist(a[1:4], b[1:4]) / dt, 3) if dt > 0 else 0.0

    res = {"loop_time_s": round(loop_time, 3), "dt_s": DT, "hero_index": hero_i,
           "vessel_time_s": round(hero["time_s"][-1], 3), "vessel_time_median_s": round(med, 3),
           "segments": seg_out, "events": events,
           "columns": ["t_s", "x", "y", "z", "temp_c", "speed_ms", "segment_index", "state"],
           "segment_names": order, "samples": samples}
    with open(os.path.join(OUT, "molecule_path.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, separators=(",", ":"))
    print(f"loop time {loop_time:.2f} s, {len(samples)} samples, N-16 birth {t_birth:.2f} s, "
          f"decay {t_decay:.2f} s ({t_decay - t_birth:.2f} s later), max speed {max(s[5] for s in samples):.1f} m/s")
    for s in seg_out:
        print(f"  {s['name']:17s} {s['t_enter_s']:6.2f} -> {s['t_exit_s']:6.2f} s")


if __name__ == "__main__":
    main()
