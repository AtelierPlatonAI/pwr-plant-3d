"""Shared access to data/geometry.json and data/palette.json.

    from pwr.geom import G, P
    G("vessel.inner_radius")        -> 2.197 (value only)
    G.raw("vessel.inner_radius")    -> {"v": 2.197, "st": "table", "src": "..."}
    P("temperature_stops")          -> palette entry
    PL("cooling_tower.throat_radius") -> value from data/plant.json (secondary, tertiary, site)
    tower_radius(h)                 -> inner radius of the cooling tower shell at height h above grade

Works from Blender's Python too (only json/os needed): add the repo root to sys.path.
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Store:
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


G = _Store(os.path.join(ROOT, "data", "geometry.json"))
P = _Store(os.path.join(ROOT, "data", "palette.json"))
PL = _Store(os.path.join(ROOT, "data", "plant.json"))


def tower_radius(h):
    """Inner radius (m) of the hyperbolic cooling tower shell at height h (m) above grade.

    Two hyperbolas r = r_t * sqrt(1 + ((h - h_t) / b)^2) meeting at the throat: the lower one passes
    through (air_inlet_height, base_radius), the upper one through (height_above_grade, top_radius).
    Below the air inlet top there is no shell (open ring on columns): returns base_radius there.
    Shared by the CFD mesh and the Blender model so both use the same shape.
    """
    r_t, h_t = PL("cooling_tower.throat_radius"), PL("cooling_tower.throat_above_grade")
    h0, r0 = PL("cooling_tower.air_inlet_height"), PL("cooling_tower.base_radius")
    h1, r1 = PL("cooling_tower.height_above_grade"), PL("cooling_tower.top_radius")
    if h <= h0:
        return r0
    ref_h, ref_r = (h0, r0) if h <= h_t else (h1, r1)
    b = abs(ref_h - h_t) / math.sqrt(max((ref_r / r_t) ** 2 - 1.0, 1e-9))
    return r_t * math.sqrt(1.0 + ((h - h_t) / b) ** 2)
