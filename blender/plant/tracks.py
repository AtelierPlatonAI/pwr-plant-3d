"""Molecule tracks of out/molecules.json as numpy arrays (no bpy, no scipy: used by video_plan.py and by Blender's animate.py)."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Track:
    """Samples of one molecule of out/molecules.json as numpy arrays, interpolated linearly in its own simulated time."""

    def __init__(self, m):
        S = np.array(m["samples"], dtype=float)
        self.name = m["name"]
        self.circuit = m["circuit"]
        self.t, self.xyz = S[:, 0], S[:, 1:4]
        self.temp, self.p, self.speed = S[:, 4], S[:, 5], S[:, 6]
        self.segidx, self.phase = S[:, 7].astype(int), S[:, 8].astype(int)
        self.segments = m["segments"]
        self.events = {e["name"]: float(e["t_s"]) for e in m["events"]}
        self.t_end = float(self.t[-1])
        d = np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(d)]) + np.arange(len(self.t)) * 1e-9   # strictly increasing arclength

    def pos(self, t):
        t = np.clip(t, self.t[0], self.t_end)
        return np.array([np.interp(t, self.t, self.xyz[:, k]) for k in range(3)])

    def temp_at(self, t):
        return float(np.interp(t, self.t, self.temp))

    def p_at(self, t):
        return float(np.interp(t, self.t, self.p))

    def phase_at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))
        return int(self.phase[i])

    def seg_at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))
        return int(self.segidx[i])

    def s_at(self, t):
        return float(np.interp(np.clip(t, self.t[0], self.t_end), self.t, self.s))

    def pos_at_s(self, s):
        s = np.clip(s, 0.0, self.s[-1])
        return np.array([np.interp(s, self.s, self.xyz[:, k]) for k in range(3)])

    def t_at_s(self, s):
        return float(np.interp(s, self.s, self.t))


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# Film v4 (spec/story_plant_v4.md section 3): the molecule tracks of out/molecules.json come from a layout estimate, the rendered meshes are the
# reference. Measured on the rendered meshes (animate.py --exec, rays in the cross section): the vessel outlet bore (inner radius 0.368 m) starts at
# x = 2.4 m and the hot leg is a straight tube on the line y = 0, z = 0 up to x = 8.75 m, then the 1.48 m fillet to the steam generator nozzle (the
# track follows that arc already). The track ran at z = 0.25 m in the nozzle and came down to the axis only at x = 4 m: the crowd floated above the pipe.
HOT_LEG_AXIS_X = (2.0, 2.4)          # x range (m) over which the m1 track comes down to the axis of the rendered bore


def correct_samples(m):
    """Return the samples of a molecule dict moved onto the rendered geometry (see the constants above). Time stamps and every other column are kept."""
    S = np.array(m["samples"], dtype=float)
    if m["name"] == "m1":
        names = [sg["name"] for sg in m["segments"]]
        sel = np.isin(S[:, 7].astype(int), [names.index("outlet_nozzle"), names.index("hot_leg")]) & (S[:, 1] < 5.0)      # beyond x = 5 m the track is on the axis and on the elbow already
        w = np.where(sel, _smooth((S[:, 1] - HOT_LEG_AXIS_X[0]) / (HOT_LEG_AXIS_X[1] - HOT_LEG_AXIS_X[0])), 0.0)
        S[:, 2] *= 1.0 - w
        S[:, 3] *= 1.0 - w
    m = dict(m)
    m["samples"] = S.tolist()
    return m


def load_tracks(corrected=True):
    """All tracks of out/molecules.json. corrected=False gives the v3 paths (checks that compare the two films)."""
    d = json.load(open(os.path.join(ROOT, "out", "molecules.json")))
    return {m["name"]: Track(correct_samples(m) if corrected else m) for m in d["molecules"]}
