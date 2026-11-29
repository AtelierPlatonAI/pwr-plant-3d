"""Shared helpers for the 1D models of fuel/, secondary/ and tertiary/.

Water and steam properties come from IAPWS-IF97 (package iapws). Pressures in Pa, temperatures in degC,
enthalpies in J/kg unless a name says otherwise.
"""
import json
import math
import os
import sys

import numpy as np
from iapws import IAPWS97

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from pwr.geom import G, PL  # noqa: E402

GRAV = 9.80665


class Params:
    """Access to a params.json file in the {v, st, src} format: P("a.b") -> value."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            self.data = json.load(fh)

    def raw(self, key):
        node = self.data
        for part in key.split("."):
            node = node[part]
        return node

    def __call__(self, key):
        node = self.raw(key)
        return node["v"] if isinstance(node, dict) and "v" in node else node


# ---------------------------------------------------------------- water properties
def pt(p_pa, t_c):
    return IAPWS97(P=p_pa / 1e6, T=t_c + 273.15)


def ph(p_pa, h_j):
    return IAPWS97(P=p_pa / 1e6, h=h_j / 1e3)


def ps(p_pa, s_j):
    return IAPWS97(P=p_pa / 1e6, s=s_j / 1e3)


def sat(p_pa, x):
    return IAPWS97(P=p_pa / 1e6, x=x)


def tsat_c(p_pa):
    return IAPWS97(P=p_pa / 1e6, x=0).T - 273.15


def psat_pa(t_c):
    return IAPWS97(T=t_c + 273.15, x=0).P * 1e6


def hJ(state):
    return state.h * 1e3


def quality(state):
    """Vapour mass fraction clipped to 0..1 (1 for superheated steam, 0 for liquid)."""
    x = getattr(state, "x", None)
    if x is None:
        return 1.0
    return float(min(max(x, 0.0), 1.0))


# ---------------------------------------------------------------- 3D paths
_PATH_CACHE = {}


def _paths(module):
    if module not in _PATH_CACHE:
        path = os.path.join(ROOT, "out", f"paths_{module}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                _PATH_CACHE[module] = json.load(fh)
        else:
            _PATH_CACHE[module] = None
    return _PATH_CACHE[module]


def polyline_length(points):
    pts = np.asarray(points, float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def path_length(module, name):
    """Arc length (m) of segment `name` in out/paths_<module>.json, or None when the file or segment is missing."""
    data = _paths(module)
    if not data:
        return None
    seg = data.get("segments", {}).get(name)
    if not seg or len(seg) < 2:
        return None
    return polyline_length(seg)


def path_point(module, name):
    data = _paths(module)
    if not data:
        return None
    return data.get("points", {}).get(name)


def seg_length(module, name, fallback):
    """(length_m, source) with the 3D path when it exists, else the params fallback."""
    ln = path_length(module, name)
    if ln is not None and ln > 0:
        return ln, f"paths_{module}"
    return float(fallback), "params"


def manhattan(points):
    pts = np.asarray(points, float)
    return float(np.abs(np.diff(pts, axis=0)).sum())


# ---------------------------------------------------------------- segment assembly
class Profile:
    """Along-path profile of one segment: arrays on s in 0..1 (s sorted, first 0, last 1)."""

    def __init__(self, name, label_fr, length, source, s, t_rel, temp, p, x, v, followed):
        self.name, self.label_fr, self.length, self.source = name, label_fr, length, source
        self.s, self.t_rel = np.asarray(s, float), np.asarray(t_rel, float)
        self.temp, self.p, self.x, self.v = (np.asarray(a, float) for a in (temp, p, x, v))
        self.followed = followed

    @property
    def transit(self):
        return float(self.t_rel[-1])


def profile_from_speed(name, label_fr, length, source, followed, s, v, temp, p, x, n_int=400):
    """Build a Profile when the local path speed v(s) (m/s) is known: t = integral of L ds / v.

    s, v, temp, p, x are callables of s (array) or arrays on the grid `s`."""
    s = np.asarray(s, float)
    fine = np.linspace(0.0, 1.0, n_int)
    vf = np.maximum(np.asarray(v(fine) if callable(v) else np.interp(fine, s, v), float), 1e-9)
    inv = length / vf
    tf = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(fine))])
    t = np.interp(s, fine, tf)
    ev = lambda f: np.asarray(f(s) if callable(f) else f, float)  # noqa: E731
    vs = np.maximum(ev(v), 1e-9)
    return Profile(name, label_fr, length, source, s, t, ev(temp), ev(p), ev(x), vs, followed)


def profile_from_time(name, label_fr, length, source, followed, s, t_rel, temp, p, x):
    """Profile when the time along the path is known; speed is the local derivative L ds/dt (constant if one interval)."""
    s, t_rel = np.asarray(s, float), np.asarray(t_rel, float)
    v = np.empty_like(s)
    ds = np.diff(s) * length
    dt = np.maximum(np.diff(t_rel), 1e-12)
    vv = ds / dt
    v[:-1], v[-1] = vv, vv[-1]
    v[1:] = 0.5 * (v[1:] + vv)
    return Profile(name, label_fr, length, source, s, t_rel, temp, p, x, v, followed)


def thin(profile, max_points):
    """Reduce a profile to at most max_points samples (uniformly in index), keeping the end points."""
    n = len(profile.s)
    if n <= max_points:
        return np.arange(n)
    idx = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    return idx


def assemble(profiles, t0=0.0, max_points=None, keep_last=True):
    """Chain profiles in time. Returns (segments list, samples list, end time).

    Each profile may carry an attribute `max_points`; `max_points` here is the default."""
    segments, samples = [], []
    t = t0
    for k, pr in enumerate(profiles):
        t_enter, t_exit = t, t + pr.transit
        segments.append({
            "name": pr.name, "label_fr": pr.label_fr, "length_m": round(pr.length, 4), "length_source": pr.source,
            "t_enter_s": round(t_enter, 6), "t_exit_s": round(t_exit, 6),
            "p_in_pa": round(float(pr.p[0]), 1), "p_out_pa": round(float(pr.p[-1]), 1),
            "t_in_c": round(float(pr.temp[0]), 3), "t_out_c": round(float(pr.temp[-1]), 3),
            "x_in": round(float(pr.x[0]), 5), "x_out": round(float(pr.x[-1]), 5),
            "v_mean_ms": round(pr.length / max(pr.transit, 1e-12), 5), "followed": pr.followed,
        })
        mp = getattr(pr, "max_points", None) or max_points
        idx = thin(pr, mp) if mp else np.arange(len(pr.s))
        last = k == len(profiles) - 1
        for i in idx:
            if i == len(pr.s) - 1 and not (last and keep_last):
                continue  # the next segment starts at the same instant
            samples.append([round(t_enter + float(pr.t_rel[i]), 6), k, round(float(pr.s[i]), 5), round(float(pr.temp[i]), 3),
                            round(float(pr.p[i]), 1), round(float(pr.x[i]), 5), round(float(pr.v[i]), 5)])
        t = t_exit
    return segments, samples, t


MOLECULE_COLUMNS = ["t_s", "segment_index", "s_frac", "temp_c", "p_pa", "quality", "speed_ms"]


def check(name, ok, value):
    return {"name": name, "ok": bool(ok), "value": str(value)}


def time_checks(segments, label=""):
    """Segment times are positive and each starts when the previous one ends."""
    ok_pos = all(s["t_exit_s"] > s["t_enter_s"] for s in segments)
    gaps = [abs(segments[i + 1]["t_enter_s"] - segments[i]["t_exit_s"]) for i in range(len(segments) - 1)]
    return [check(f"{label}transit times positive", ok_pos, f"min {min(s['t_exit_s'] - s['t_enter_s'] for s in segments):.3g} s"),
            check(f"{label}times continuous", max(gaps) < 1e-4 if gaps else True, f"max gap {max(gaps) if gaps else 0:.2g} s")]
