"""Shared helpers of the tower CFD: parameters, local frame, atmosphere, moist air."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from pwr.geom import PL, tower_radius  # noqa: E402

CASE = os.environ.get("TOWER_CASE", os.path.join(HERE, "case"))
OUT = os.path.join(ROOT, "out", "cfd_tower")

with open(os.path.join(HERE, "params.json"), encoding="utf-8") as fh:
    _PRM = json.load(fh)


def P(key):
    node = _PRM[key]
    return node["v"] if isinstance(node, dict) and "v" in node else node


# ---- constants of moist air (same as solver/towerFoam/moist.H) ------------------------------------
CPD, CPV, CPL, L0, RD, EPS, TZERO, GRAV = 1005.0, 1860.0, 4186.0, 2.501e6, 287.05, 0.622, 273.15, 9.81


def qsat(T, p):
    """Saturation specific humidity over water (Sonntag), T in K, p in Pa; works on numpy arrays too."""
    import numpy as np
    Tc = np.clip(np.asarray(T, float) - TZERO, -40.0, 60.0)
    es = np.minimum(611.2 * np.exp(17.62 * Tc / (243.12 + Tc)), 0.5 * np.asarray(p, float))
    return EPS * es / (p - (1.0 - EPS) * es)


# ---- tower geometry (all from plant.json) ------------------------------------------------------
class Tower:
    def __init__(self, quality=None):
        self.H = PL("cooling_tower.height_above_grade")
        self.h0 = PL("cooling_tower.air_inlet_height")
        self.R0 = PL("cooling_tower.base_radius")
        self.Rtop = PL("cooling_tower.top_radius")
        self.Rthroat = PL("cooling_tower.throat_radius")
        self.fill_bottom = PL("cooling_tower.fill_bottom_above_grade")
        self.fill_top = self.fill_bottom + PL("cooling_tower.fill_height")
        self.spray = PL("cooling_tower.spray_above_grade")
        self.elim = PL("cooling_tower.drift_eliminator_above_grade")
        self.center = list(PL("site.cooling_tower_center_xy"))
        self.grade_z = PL("site.grade_z")
        self.wind_toward = PL("ambient.wind_toward_deg")
        # zone layers (bottom, top) above grade
        spray_top = max(self.spray, self.fill_top + 0.5)
        elim_top = max(self.elim, spray_top + 0.5)
        self.zones = {"rain": (0.0, self.fill_bottom), "fill": (self.fill_bottom, self.fill_top),
                      "spray": (self.fill_top, spray_top), "eliminator": (spray_top, elim_top)}
        self.dz = None
        if quality:
            # snap the zone limits to the cell layers of the ring refinement, one layer at least per zone
            self.dz = P("domain")["base_cell"] / 2 ** P("mesh")[quality]["ring"]
            edges, prev = {}, 0.0
            for name, (z0, z1) in self.zones.items():
                top = max(round(z1 / self.dz) * self.dz, prev + self.dz)
                edges[name] = (prev, top)
                prev = top
            self.zones_nominal = dict(self.zones)
            self.zones = edges

    def radius(self, z):
        return tower_radius(z)

    def shell_height_levels(self, step=1.0):
        n = max(int(math.ceil((self.H - self.h0) / step)), 10)
        zs = [self.h0 + (self.H - self.h0) * i / n for i in range(n + 1)]
        if self.Rthroat and PL("cooling_tower.throat_above_grade") not in zs:
            zs = sorted(set(zs + [PL("cooling_tower.throat_above_grade")]))
        return zs

    # local frame (x' downwind, y' crosswind, z above grade, origin on the tower axis) <-> site frame
    def to_site(self, pts):
        import numpy as np
        a = math.radians(self.wind_toward)
        c, s = math.cos(a), math.sin(a)
        pts = np.asarray(pts, float)
        out = np.empty_like(pts)
        out[..., 0] = self.center[0] + pts[..., 0] * c - pts[..., 1] * s
        out[..., 1] = self.center[1] + pts[..., 0] * s + pts[..., 1] * c
        out[..., 2] = self.grade_z + pts[..., 2]
        return out

    def to_local(self, pts):
        import numpy as np
        a = math.radians(self.wind_toward)
        c, s = math.cos(a), math.sin(a)
        pts = np.asarray(pts, float)
        dx, dy = pts[..., 0] - self.center[0], pts[..., 1] - self.center[1]
        out = np.empty_like(pts)
        out[..., 0] = dx * c + dy * s
        out[..., 1] = -dx * s + dy * c
        out[..., 2] = pts[..., 2] - self.grade_z
        return out


# ---- ambient atmosphere (closed forms, constant mixing ratio, constant lapse rate) --------------
class Ambient:
    def __init__(self):
        import numpy as np
        self.T0 = PL("ambient.dry_bulb") + TZERO
        self.p0 = PL("ambient.pressure")
        self.RH = PL("ambient.relative_humidity")
        self.U10 = PL("ambient.wind_speed_10m")
        self.alpha = P("wind_exponent")
        self.gamma = P("lapse_rate_k_m")
        self.z0 = P("roughness_z0")
        self.q0 = float(self.RH * qsat(self.T0, self.p0))
        self.Rm = RD * (1.0 + 0.608 * self.q0)
        self.expo = GRAV / (self.Rm * self.gamma)
        self.ustar = 0.41 * self.U10 / math.log(10.0 / self.z0 + 1.0)
        self.k = self.ustar ** 2 / math.sqrt(0.09)

    def T(self, z):
        return self.T0 - self.gamma * z

    def p(self, z):
        return self.p0 * (self.T(z) / self.T0) ** self.expo

    def rho(self, z):
        return self.p(z) / (self.Rm * self.T(z))

    def p_rgh(self, z):
        return self.p(z) + self.rho(z) * GRAV * z

    def Hm(self, z):
        Tc = self.T(z) - TZERO
        q = self.q0
        return ((1 - q) * CPD + q * CPV) * Tc + q * L0

    def U(self, z):
        return self.U10 * (max(z, 1.0) / 10.0) ** self.alpha

    def omega(self, z):
        return self.ustar ** 3 / (0.41 * (z + self.z0) * 0.09 * self.k)


def heat_duty():
    """(total heat to the air in W, source) from out/tertiary1d.json for_cfd if present, else plant.json."""
    path = os.path.join(ROOT, "out", "tertiary1d.json")
    if os.path.exists(path):
        try:
            fc = json.load(open(path, encoding="utf-8")).get("for_cfd")
            if fc:
                return fc
        except Exception:
            pass
    return None
