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


def load_tracks():
    d = json.load(open(os.path.join(ROOT, "out", "molecules.json")))
    return {m["name"]: Track(m) for m in d["molecules"]}
