"""Build the fluid-domain surface of the reactor vessel (STL with named regions).

Fluid = (vessel interior + inlet nozzle bores - core barrel shell - outlet sleeves) + outlet nozzle bores.
Regions: inlet_1..4, outlet_1..4, walls. Everything comes from data/geometry.json (+ cfd/params.json).

    python cfd/make_geometry.py            # writes cfd/case/constant/triSurface/vessel.stl

All dimensions in metres. The domain stops at the upper support plate (z = internals.upper_support_plate_z0).
"""
import json
import math
import os
import sys

import numpy as np
import manifold3d as mf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pwr.geom import G  # noqa: E402

with open(os.path.join(HERE, "params.json"), encoding="utf-8") as fh:
    PARAMS = json.load(fh)


def nozzle_layout():
    """Nozzle azimuths (deg) of the 4 inlets and 4 outlets, loop k = 1..4."""
    az_in0 = G("vessel.inlet_nozzle_azimuth")
    inlets = [az_in0 + 90.0 * k for k in range(4)]
    outlets = list(G("vessel.other_loops_outlet_azimuths"))
    return inlets, outlets


def horizontal_cylinder(radius, x0, x1, azimuth_deg, segments):
    """Cylinder along the radial direction at `azimuth_deg`, from axial distance x0 to x1, at z = 0."""
    cyl = mf.Manifold.cylinder(x1 - x0, radius, circular_segments=segments)  # along +z
    cyl = cyl.rotate((0.0, 90.0, 0.0)).translate((x0, 0.0, 0.0))             # along +x
    return cyl.rotate((0.0, 0.0, azimuth_deg))


def revolved(points):
    """Revolve a (radius, z) polygon around the vessel axis."""
    seg = int(PARAMS["revolve_segments"]["v"])
    return mf.Manifold.revolve(mf.CrossSection([points]), seg)


def build():
    r_ves = G("vessel.inner_radius")
    z_head_c = G("vessel.bottom_head_center_z")
    z_top = G("internals.upper_support_plate_z0")
    r_bar_i = G("internals.barrel_inner_radius")
    r_bar_o = G("internals.barrel_outer_radius")
    z_bar_bot = G("internals.barrel_bottom_z")
    r_in = G("vessel.inlet_nozzle_id") / 2.0
    r_out = G("vessel.outlet_nozzle_id") / 2.0
    r_end = G("vessel.nozzle_end_radius")
    wall = PARAMS["outlet_sleeve_wall"]["v"]
    sleeve_x0 = PARAMS["outlet_sleeve_start_axial"]["v"]
    overshoot = PARAMS["outlet_sleeve_overshoot"]["v"]
    bore_inset = PARAMS["outlet_bore_inset_in_barrel"]["v"]
    nseg = int(PARAMS["nozzle_segments"]["v"])
    inlets, outlets = nozzle_layout()

    # vessel interior: hemispherical bottom head + cylinder, closed by a plane at the upper support plate
    arc = [(r_ves * math.cos(t), z_head_c + r_ves * math.sin(t)) for t in np.linspace(-math.pi / 2, 0.0, 91)]
    vessel = revolved(arc + [(r_ves, z_top), (0.0, z_top)])

    # core barrel: thin shell from its bottom up to above the domain top
    barrel = revolved([(r_bar_i, z_bar_bot), (r_bar_o, z_bar_bot), (r_bar_o, z_top + 0.5), (r_bar_i, z_top + 0.5)])

    # inlet bores start inside the downcomer gap and run to the nozzle end plane
    x_in0 = 0.5 * (r_bar_o + r_ves)
    fluid = vessel
    for az in inlets:
        fluid = fluid + horizontal_cylinder(r_in, x_in0, r_end, az, nseg)
    fluid = fluid - barrel

    # solid tube around each outlet nozzle where it crosses the downcomer, then the bore itself
    # (the tube is cut to a ring starting inside the barrel shell, so no surface is coincident with the barrel)
    ring = revolved([(0.5 * (r_bar_i + r_bar_o), z_bar_bot - 0.5), (r_ves + overshoot, z_bar_bot - 0.5),
                     (r_ves + overshoot, z_top + 0.5), (0.5 * (r_bar_i + r_bar_o), z_top + 0.5)])
    for az in outlets:
        fluid = fluid - (horizontal_cylinder(r_out + wall, sleeve_x0, r_ves + overshoot, az, nseg) ^ ring)
    for az in outlets:
        fluid = fluid + horizontal_cylinder(r_out, r_bar_i - bore_inset, r_end, az, nseg)
    return fluid, dict(r_in=r_in, r_out=r_out, r_end=r_end, inlets=inlets, outlets=outlets)


def label_triangles(tris, info):
    """Return a region name per triangle from its centroid (end caps of the nozzles, else walls)."""
    names = []
    cen = tris.mean(axis=1)
    for c in cen:
        name = "walls"
        for kind, azs, rad in (("inlet", info["inlets"], info["r_in"]), ("outlet", info["outlets"], info["r_out"])):
            for k, az in enumerate(azs):
                a = math.radians(az)
                axial = c[0] * math.cos(a) + c[1] * math.sin(a)
                lateral = math.hypot(-c[0] * math.sin(a) + c[1] * math.cos(a), c[2])
                if abs(axial - info["r_end"]) < 1e-4 and lateral <= rad + 1e-3:
                    name = f"{kind}_{k + 1}"
        names.append(name)
    return names


def write_stl(path, tris, names):
    regions = {}
    for t, n in zip(tris, names):
        regions.setdefault(n, []).append(t)
    with open(path, "w", encoding="ascii") as fh:
        for name, tl in regions.items():
            fh.write(f"solid {name}\n")
            for t in tl:
                nrm = np.cross(t[1] - t[0], t[2] - t[0])
                ln = np.linalg.norm(nrm)
                nrm = nrm / ln if ln > 0 else nrm
                fh.write(f" facet normal {nrm[0]:.6e} {nrm[1]:.6e} {nrm[2]:.6e}\n  outer loop\n")
                for v in t:
                    fh.write(f"   vertex {v[0]:.9e} {v[1]:.9e} {v[2]:.9e}\n")
                fh.write("  endloop\n endfacet\n")
            fh.write(f"endsolid {name}\n")
    return {k: len(v) for k, v in regions.items()}


def main():
    fluid, info = build()
    if fluid.status().name.replace("_", "").upper() != "NOERROR":
        raise SystemExit(f"CSG failed: {fluid.status()}")
    mesh = fluid.to_mesh64() if hasattr(fluid, "to_mesh64") else fluid.to_mesh()
    verts = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    tris = verts[np.asarray(mesh.tri_verts)]
    names = label_triangles(tris, info)
    out = os.path.join(HERE, "case", "constant", "triSurface", "vessel.stl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    counts = write_stl(out, tris, names)
    bb = fluid.bounding_box()
    print(f"fluid volume {fluid.volume():.2f} m3, genus {fluid.genus()}, bbox {np.round(bb, 3).tolist()}")
    print("triangles per region:", counts)
    print("wrote", out)


if __name__ == "__main__":
    main()
