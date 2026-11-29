"""Streamline tracking in Python on the cell-centre velocity field of the converged OpenFOAM case.

Why not the OpenFOAM streamLine function object: lines that hit the core barrel (jet impingement) or a
wall in a stagnation zone are removed there (about 60 % of the inlet seeds were lost on the coarse mesh).
Here the tracks slide along the walls using the analytic signed distance of the fluid domain.
"""
import glob
import math
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pwr.geom import G  # noqa: E402
from make_geometry import nozzle_layout  # noqa: E402

CASE = os.path.join(HERE, "case")


def read_internal_field(path, width):
    """Internal field of an OpenFOAM volScalar/VectorField file (binary or ascii, nonuniform) as (n, width)."""
    raw = open(path, "rb").read()
    binary = re.search(rb"format\s+binary", raw[:2000]) is not None
    m = re.search(rb"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(", raw)
    if m is None:
        raise ValueError(f"{path}: no nonuniform internalField")
    n = int(m.group(1))
    start = m.end()
    if binary:
        data = np.frombuffer(raw[start:start + 8 * n * width], dtype="<f8")
    else:
        body = raw[start:start + 80 * n * width + 1000].replace(b"(", b" ").replace(b")", b" ")
        data = np.array(body.split()[:n * width], dtype=float)
    return data.reshape(n, width)


def load_cells():
    """Cell centres and velocities of all processors at the latest time."""
    times = sorted({float(os.path.basename(d)) for d in glob.glob(os.path.join(CASE, "processor0", "[0-9]*"))
                    if float(os.path.basename(d)) > 0})
    tname = [os.path.basename(d) for d in glob.glob(os.path.join(CASE, "processor0", "[0-9]*"))
             if float(os.path.basename(d)) == times[-1]][0]
    cs, us = [], []
    for proc in sorted(glob.glob(os.path.join(CASE, "processor[0-9]*"))):
        cs.append(read_internal_field(os.path.join(proc, tname, "C"), 3))
        us.append(read_internal_field(os.path.join(proc, tname, "U"), 3))
    return np.vstack(cs), np.vstack(us)


# ---- analytic signed distance of the fluid domain (positive inside the water) -------------------
class Domain:
    def __init__(self):
        self.r_ves = G("vessel.inner_radius")
        self.z_hc = G("vessel.bottom_head_center_z")
        self.z_top = G("internals.upper_support_plate_z0")
        self.r_bi = G("internals.barrel_inner_radius")
        self.r_bo = G("internals.barrel_outer_radius")
        self.z_bb = G("internals.barrel_bottom_z")
        self.r_in = G("vessel.inlet_nozzle_id") / 2
        self.r_out = G("vessel.outlet_nozzle_id") / 2
        self.r_end = G("vessel.nozzle_end_radius")
        import json
        with open(os.path.join(HERE, "params.json"), encoding="utf-8") as fh:
            prm = json.load(fh)
        self.wall = prm["outlet_sleeve_wall"]["v"]
        self.sleeve_x0 = prm["outlet_sleeve_start_axial"]["v"]
        self.bore_inset = prm["outlet_bore_inset_in_barrel"]["v"]
        ins, outs = nozzle_layout()
        self.ins = [self._frame(a) for a in ins]
        self.outs = [self._frame(a) for a in outs]

    @staticmethod
    def _frame(az):
        a = math.radians(az)
        return np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])

    def _axis(self, p, fr):
        er, et = fr
        return p @ er, np.hypot(p @ et, p[:, 2])

    def sdf(self, p):
        r = np.hypot(p[:, 0], p[:, 1])
        rho = np.where(p[:, 2] > self.z_hc, r, np.sqrt(r ** 2 + (p[:, 2] - self.z_hc) ** 2))
        d = np.minimum(self.r_ves - rho, self.z_top - p[:, 2])                    # vessel interior
        for fr in self.ins:                                                       # inlet bores
            ax, lat = self._axis(p, fr)
            d = np.maximum(d, np.minimum(np.minimum(self.r_in - lat, self.r_end - ax), ax - 0.5 * (self.r_bo + self.r_ves)))
        # barrel shell (solid) and outlet tubes in the downcomer (solid)
        half = 0.5 * (self.r_bo - self.r_bi)
        solid = np.minimum(half - np.abs(r - 0.5 * (self.r_bo + self.r_bi)), np.minimum(p[:, 2] - self.z_bb, 10.0))
        for fr in self.outs:
            ax, lat = self._axis(p, fr)
            tube = np.minimum(np.minimum(self.r_out + self.wall - lat, ax - self.sleeve_x0), r - 0.5 * (self.r_bi + self.r_bo))
            solid = np.maximum(solid, tube)
        d = np.minimum(d, -solid)
        for fr in self.outs:                                                      # outlet bores
            ax, lat = self._axis(p, fr)
            d = np.maximum(d, np.minimum(np.minimum(self.r_out - lat, self.r_end - ax), ax - (self.r_bi - self.bore_inset)))
        return d

    def normal(self, p, h=2e-3):
        g = np.zeros_like(p)
        for k in range(3):
            e = np.zeros(3); e[k] = h
            g[:, k] = (self.sdf(p + e) - self.sdf(p - e)) / (2 * h)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        return g / np.maximum(n, 1e-12)

    def at_outlet(self, p):
        out = np.zeros(len(p), bool)
        for fr in self.outs:
            ax, lat = self._axis(p, fr)
            out |= (ax > self.r_end - 0.04) & (lat < self.r_out + 0.03)
        return out


def track(seeds, cells, vel, step=0.02, max_len=120.0, margin=0.004, k=8):
    """Track all seeds together with RK2 steps of fixed length `step` along the velocity direction.

    Returns a list of (points, velocities, finished) per seed."""
    dom = Domain()
    tree = cKDTree(cells)

    def u_at(p):
        d, idx = tree.query(p, k=k, workers=-1)
        w = 1.0 / np.maximum(d, 1e-4) ** 2
        return (vel[idx] * w[..., None]).sum(axis=1) / w.sum(axis=1)[:, None]

    n = len(seeds)
    pos = np.array(seeds, dtype=float)
    alive = np.ones(n, bool)
    done = np.zeros(n, bool)
    paths = [[pos[i].copy()] for i in range(n)]
    vels = [[u_at(pos[i:i + 1])[0]] for i in range(n)]
    for it in range(int(max_len / step)):
        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        p = pos[idx]
        u1 = u_at(p)
        s1 = np.linalg.norm(u1, axis=1)
        d1 = u1 / np.maximum(s1, 1e-9)[:, None]
        pm = p + 0.5 * step * d1
        u2 = u_at(pm)
        d2 = u2 / np.maximum(np.linalg.norm(u2, axis=1), 1e-9)[:, None]
        pn = p + step * d2
        # wall handling: push back inside the water; the normal step component is lost, so the track slides
        sd = dom.sdf(pn)
        bad = sd < margin
        if bad.any():
            nrm = dom.normal(pn[bad])
            pn[bad] = pn[bad] + nrm * (margin - sd[bad])[:, None]
        un = u_at(pn)
        for j, i in enumerate(idx):
            pos[i] = pn[j]
            paths[i].append(pn[j].copy())
            vels[i].append(un[j])
        fin = dom.at_outlet(pn)
        stuck = np.linalg.norm(un, axis=1) < 1e-3
        done[idx[fin]] = True
        alive[idx[fin | stuck]] = False
    return [(np.array(paths[i]), np.array(vels[i]), bool(done[i])) for i in range(n)]
