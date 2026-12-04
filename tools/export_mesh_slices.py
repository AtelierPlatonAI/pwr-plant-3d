"""Export two planar slices of the 3D CFD meshes (real cut cells + cell fields) for the video.

    .venv/bin/python tools/export_mesh_slices.py [vessel|tower|all] [--skip-foam] [--walls-only]

Writes (see "Contract: out/mesh/" and "Contract additions: out/mesh/" in spec/story_plant_v2.md):
    out/mesh/{vessel,tower}_slice.json     plane A (vessel y = 0; tower vertical plane along the wind)
    out/mesh/{vessel,tower}_slice_b.json   plane B through the axis, perpendicular to A (see tools/export_mesh_walls.py for the walls)
    out/mesh/{vessel,tower}_wall.json      real wall faces (patches `walls` / `tower_shell`)
    out/mesh/{vessel,tower}_preview.png, out/mesh/summary.md

Method
    1. OpenFOAM v2512 (docker) runs `postProcess -parallel -func cutSlice` on a thin work case whose processor*/ and constant/ are
       symlinks to the solved case (the source cases are never written). The `surfaces` function object cuts the mesh with a plane
       (cuttingPlane, interpolate false: one value per cut cell) and samples U, C (cell centre) and, for the tower, T.
    2. The cut comes back as triangles; the triangles of one cell (same sampled cell centre C) are merged back into the polygon of
       that cell, so the exported faces are the real cells and the exported edges the real cell edges. Collinear vertices that the
       triangulation adds on cell faces are removed.
    3. The case frame is converted to the frame of the zone's streamlines.json (vessel: identical, geometry.json frame; tower:
       local frame x' downwind -> site frame with Tower.to_site of cfd_tower/common.py).
    4. The tower slice is cropped to the region seen by the camera (tower + plume); no decimation.

The plane is offset by PLANE_EPS metres from the axis plane: the meshes are symmetric, so the exact axis plane runs along cell
faces and would cut every cell twice.
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN_TREE = "/home/user/Projects/pwr-plant-3d"
OUT = os.path.join(MAIN_TREE, "out", "mesh")
WORK = os.path.join(OUT, "_work")

MAX_EDGES = 60000
PLANE_EPS = {"vessel": 0.0011, "tower": 0.3}  # m, offset of the cutting plane from the axis plane (see module doc)
N_PROCS = 24

VESSEL_CASE = "/home/user/Projects/pwr-loop-3d-wk-cfd/cfd/case"
TOWER_CASE = "/home/user/Projects/pwr-plant-3d-wk-tower/cfd_tower/case"
VESSEL_STREAMLINES = os.path.join(MAIN_TREE, "data", "primary", "streamlines.json")
TOWER_STREAMLINES = os.path.join(MAIN_TREE, "out", "cfd_tower", "streamlines.json")

# Tower crop in the local frame (x' downwind, z above grade), metres, with margin around the visible plume (plume_points.json:
# x' in [-61, 620] m, z up to 364 m; tower radius ~70 m, height 169 m); the domain is x' -200..1000, y' +-400, z 0..600.
TOWER_CROP = {"x_min": -100.0, "x_max": 700.0, "z_max": 400.0}
# Plane B of the tower (x' = 0, perpendicular to the wind): crop |y'| <= 150 m, z <= 300 m above grade (spec, Round 2).
TOWER_CROP_B = {"y_abs": 150.0, "z_max": 300.0}
SKIP_FOAM = False

CUT_DICT = """FoamFile {{ version 2.0; format ascii; class dictionary; object cutSlice; }}
type surfaces; libs (sampling);
writeControl writeTime;
interpolationScheme cell;
surfaceFormat vtk;
formatOptions {{ vtk {{ format ascii; }} }}
fields ({fields});
surfaces
(
    slice {{
        type cuttingPlane; planeType pointAndNormal;
        pointAndNormalDict {{ point ({px} {py} {pz}); normal ({nx} {ny} {nz}); }}
        interpolate false; triangulate false; isoMethod cell;
    }}
);
"""
CONTROL_DICT = ("FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
                "application postProcess; startFrom latestTime; stopAt endTime; endTime 100000; deltaT 1; "
                "writeControl timeStep; writeInterval 1;\n")
DECOMPOSE_DICT = ("FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
                  "numberOfSubdomains %d; method scotch;\n")


# ------------------------------------------------------------------------------------------------
# OpenFOAM cut
def run_cut(name, case, fields, point, normal):  # name: work case directory (zone, or zone_b for plane B)
    """Cut the solved case `case` with a plane (case frame) and return the path of the .vtp written by OpenFOAM."""
    wd = os.path.join(WORK, name)
    os.makedirs(os.path.join(wd, "system"), exist_ok=True)
    n_proc = 0
    for entry in sorted(os.listdir(case)):
        if entry.startswith("processor") and entry[9:].isdigit():
            link = os.path.join(wd, entry)
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.join(case, entry), link)
            n_proc += 1
    link = os.path.join(wd, "constant")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.join(case, "constant"), link)
    for f in ("fvSchemes", "fvSolution"):
        with open(os.path.join(case, "system", f), encoding="utf-8") as src, open(os.path.join(wd, "system", f), "w") as dst:
            dst.write(src.read())
    with open(os.path.join(wd, "system", "controlDict"), "w") as fh:
        fh.write(CONTROL_DICT)
    with open(os.path.join(wd, "system", "decomposeParDict"), "w") as fh:
        fh.write(DECOMPOSE_DICT % n_proc)
    with open(os.path.join(wd, "system", "cutSlice"), "w") as fh:
        fh.write(CUT_DICT.format(fields=" ".join(fields), px=point[0], py=point[1], pz=point[2],
                                 nx=normal[0], ny=normal[1], nz=normal[2]))
    out_dir = os.path.join(wd, "postProcessing", "cutSlice")
    if SKIP_FOAM and os.path.isdir(out_dir):
        t_old = sorted(os.listdir(out_dir), key=float)[-1]
        return os.path.join(out_dir, t_old, "slice.vtp"), t_old
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    inner = ("cd /work && source /usr/lib/openfoam/openfoam2512/etc/bashrc && rm -rf postProcessing && "
             f"mpirun --oversubscribe -np {n_proc} postProcess -parallel -func cutSlice -latestTime > log.cut 2>&1")
    subprocess.run(["docker", "run", "--rm", "--user", uid_gid, "-v", f"{wd}:/work", "-v", f"{case}:{case}:ro",
                    "opencfd/openfoam-default:2512", "bash", "-c", inner], check=True)
    out_dir = os.path.join(wd, "postProcessing", "cutSlice")
    times = sorted(os.listdir(out_dir), key=float)
    return os.path.join(out_dir, times[-1], "slice.vtp"), times[-1]


def read_vtp(path):
    """Ascii VTK XML PolyData with triangles: points (n,3), triangles (m,3), cell data {name: (m, k)}."""
    import xml.etree.ElementTree as ET
    piece = ET.parse(path).getroot().find(".//Piece")
    points = np.array(piece.find("Points/DataArray").text.split(), float).reshape(-1, 3)
    polys = {d.get("Name"): np.array(d.text.split(), int) for d in piece.find("Polys").findall("DataArray")}
    sizes = np.diff(np.concatenate([[0], polys["offsets"]]))
    if not np.all(sizes == 3):
        raise SystemExit(f"{path}: expected triangles only, got sizes {set(sizes.tolist())}")
    tris = polys["connectivity"].reshape(-1, 3)
    data = {}
    for d in piece.find("CellData").findall("DataArray"):
        a = np.array(d.text.split(), float)
        data[d.get("Name")] = a.reshape(len(tris), -1)
    return points, tris, data


def mesh_cell_count(case):
    with open(os.path.join(case, "constant", "polyMesh", "owner"), "rb") as fh:
        head = fh.read(2000).decode("ascii", "ignore")
    return int(head.split("nCells:")[1].split()[0])


# ------------------------------------------------------------------------------------------------
# Triangles -> cell polygons -> unique edges
def merge_cells(points, tris, cell_key, digits):
    """Group triangles by parent cell (`cell_key` rows identical) and return (vertices, faces, face_tri).

    Vertices are merged by rounded coordinates; each cell polygon is the boundary loop(s) of its triangle group."""
    key = np.round(points, digits)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    tri = inv[tris]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    orig_idx = np.nonzero(keep)[0]
    tri, cell_key = tri[keep], cell_key[keep]
    _, group = np.unique(cell_key, axis=0, return_inverse=True)
    group = group.reshape(-1)
    order = np.argsort(group, kind="stable")
    bounds = np.searchsorted(group[order], np.arange(group.max() + 2))
    faces, face_tri = [], []
    for g in range(group.max() + 1):
        t = tri[order[bounds[g]:bounds[g + 1]]]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        eu, cnt = np.unique(e, axis=0, return_counts=True)
        border = eu[cnt == 1]
        for loop in boundary_loops(border):
            if len(loop) >= 3:
                faces.append(loop)
                face_tri.append(orig_idx[order[bounds[g]]])  # a triangle of this cell: carries the sampled cell values
    return uniq, faces, np.array(face_tri)


def boundary_loops(edges):
    """Chain undirected boundary edges into closed vertex loops (a concave cell can give several loops)."""
    nxt = {}
    for a, b in edges.tolist():
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    used, loops = set(), []
    for a, b in edges.tolist():
        if (a, b) in used or (b, a) in used:
            continue
        loop, prev, cur = [a], a, b
        used.add((a, b))
        while cur != a:
            loop.append(cur)
            cands = [c for c in nxt[cur] if c != prev and (cur, c) not in used and (c, cur) not in used]
            if not cands:
                break
            used.add((cur, cands[0]))
            prev, cur = cur, cands[0]
        loops.append(loop)
    return loops


def edges_of(faces):
    es = set()
    for f in faces:
        n = len(f)
        for k in range(n):
            a, b = f[k], f[(k + 1) % n]
            if a != b:
                es.add((a, b) if a < b else (b, a))
    return es


def drop_collinear(vertices, faces, tol=1e-3):
    """Remove vertices of degree 2 in the whole edge graph whose two edges are collinear (triangulation artefacts)."""
    es = edges_of(faces)
    nbr = {}
    for a, b in es:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    drop = set()
    for v, nb in nbr.items():
        if len(nb) != 2:
            continue
        u, w = vertices[nb[0]] - vertices[v], vertices[nb[1]] - vertices[v]
        lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        if lu > 0 and lw > 0 and np.dot(u, w) / (lu * lw) < -(1.0 - tol * tol):
            drop.add(v)
    new_faces = []
    for f in faces:
        g = [v for v in f if v not in drop]
        new_faces.append(g)
    return new_faces, len(drop)


def compact(vertices, faces, fields, min_len=3):
    """Drop faces with fewer than 3 vertices, unused vertices; reindex. Returns vertices, faces, fields (aligned), edges."""
    keep = [i for i, f in enumerate(faces) if len(f) >= min_len]
    faces = [faces[i] for i in keep]
    fields = {k: np.asarray(v)[keep] for k, v in fields.items()}
    used = sorted({v for f in faces for v in f})
    remap = {v: i for i, v in enumerate(used)}
    faces = [[remap[v] for v in f] for f in faces]
    vertices = vertices[used]
    edges = sorted(edges_of(faces))
    return vertices, faces, fields, edges


# ------------------------------------------------------------------------------------------------
def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    return mod




def tower_obj():
    return load_module(os.path.join(ROOT, "cfd_tower", "common.py"), "tower_common").Tower()


def build_slice(zone, plane="a"):
    """Return (slice dict, extras dict) for zone 'vessel' or 'tower', plane 'a' or 'b'."""
    eps = PLANE_EPS[zone]
    if plane == "a":
        point_case, normal_case = [0.0, eps, 0.0], [0.0, 1.0, 0.0]  # case frame; y = 0 plane (vessel), y' = 0 plane (tower)
    else:
        point_case, normal_case = [eps, 0.0, 0.0], [1.0, 0.0, 0.0]  # perpendicular to A, also through the axis
    if zone == "vessel":
        case, fields, solver = VESSEL_CASE, ["U", "C"], "simpleFoam"
        frame = "geometry.json"
        to_frame = lambda p: p  # noqa: E731  (the vessel case is meshed in the geometry.json frame)
        transform_note = ("none: the vessel case is meshed in the geometry.json frame (origin on the vessel axis at the nozzle "
                          "centreline, z up, loop 1 hot leg along +x), like data/primary/streamlines.json")
        plane_out = {"origin": [0.0, 0.0, 0.0], "normal": normal_case}
        digits = 4
    else:
        case, fields, solver = TOWER_CASE, ["U", "C", "T"], "towerFoam"
        tower = tower_obj()
        frame = "site"
        to_frame = tower.to_site
        a = np.radians(tower.wind_toward)
        transform_note = (f"Tower.to_site of cfd_tower/common.py: rotation by wind_toward = {tower.wind_toward:g} deg about z, "
                          f"translation to the tower axis ({tower.center[0]:g}, {tower.center[1]:g}) and z + grade_z "
                          f"({tower.grade_z:g} m); case frame is x' downwind, y' crosswind, z above grade")
        n_out = [float(-np.sin(a)), float(np.cos(a)), 0.0] if plane == "a" else [float(np.cos(a)), float(np.sin(a)), 0.0]
        plane_out = {"origin": [float(tower.center[0]), float(tower.center[1]), float(tower.grade_z)], "normal": n_out}
        digits = 3
    reveal = [0.0, 0.0, 1.0]
    cells_total = mesh_cell_count(case)
    vtp, time_name = run_cut(zone if plane == "a" else zone + "_b", case, fields, point_case, normal_case)
    points, tris, data = read_vtp(vtp)
    u_tri = data["U"]
    vertices, faces, face_tri = merge_cells(points, tris, data["C"], digits)
    fld = {"U_mag": np.linalg.norm(u_tri[face_tri], axis=1)}
    if "T" in data:
        fld["T_c"] = data["T"][face_tri, 0] - 273.15
    faces, n_dropped = drop_collinear(vertices, faces)
    vertices, faces, fld, edges = compact(vertices, faces, fld)
    n_edges_full = len(edges)
    crop_info = "none (the whole slice of the case domain is exported)"
    if zone == "tower":
        # crop to the region seen by the camera, in the local frame (x' downwind, y' crosswind, z above grade)
        loc = np.array(vertices)
        centroid = np.array([loc[f].mean(axis=0) for f in faces])
        if plane == "a":
            keep = ((centroid[:, 0] >= TOWER_CROP["x_min"]) & (centroid[:, 0] <= TOWER_CROP["x_max"])
                    & (centroid[:, 2] <= TOWER_CROP["z_max"]))
            crop_info = (f"local frame x' in [{TOWER_CROP['x_min']:g}, {TOWER_CROP['x_max']:g}] m (domain -200..1000), "
                         f"z in [0, {TOWER_CROP['z_max']:g}] m above grade (domain 0..600), whole y' = 0 plane; cells kept whole "
                         f"(by cell centroid), {n_edges_full} edges before the crop")
        else:
            keep = (np.abs(centroid[:, 1]) <= TOWER_CROP_B["y_abs"]) & (centroid[:, 2] <= TOWER_CROP_B["z_max"])
            crop_info = (f"local frame |y'| <= {TOWER_CROP_B['y_abs']:g} m (domain +-400), z in [0, {TOWER_CROP_B['z_max']:g}] m "
                         f"above grade (domain 0..600), plane x' = 0; cells kept whole (by cell centroid), "
                         f"{n_edges_full} edges before the crop")
        faces = [f for f, k in zip(faces, keep) if k]
        fld = {k: v[keep] for k, v in fld.items()}
        vertices, faces, fld, edges = compact(vertices, faces, fld)
    out_vertices = to_frame(vertices)
    ranges = {k: [float(v.min()), float(v.max())] for k, v in fld.items()}
    units = {"U_mag": "m/s", "T_c": "C"}
    doc = {"zone": zone, "frame": frame, "solver": solver, "cells_total": cells_total, "plane": plane_out,
           "vertices": np.round(out_vertices, 4).tolist(), "edges": [list(e) for e in edges], "faces": faces,
           "fields": {k: np.round(v, 4).tolist() for k, v in fld.items()},
           "units": {k: units[k] for k in fld}, "ranges": ranges, "reveal_axis": reveal}
    extras = {"time": time_name, "transform_note": transform_note, "crop_info": crop_info, "n_collinear_dropped": n_dropped,
              "n_edges_uncropped": n_edges_full, "local_vertices": vertices}
    return doc, extras


# ------------------------------------------------------------------------------------------------
def validate(doc):
    """Quick contract check; returns a list of problems (empty when fine)."""
    bad = []
    for k in ("zone", "frame", "solver", "cells_total", "plane", "vertices", "edges", "faces", "fields", "units", "ranges",
              "reveal_axis"):
        if k not in doc:
            bad.append(f"missing key {k}")
    if bad:
        return bad
    nv, nf = len(doc["vertices"]), len(doc["faces"])
    if len(doc["edges"]) > MAX_EDGES:
        bad.append(f"{len(doc['edges'])} edges > {MAX_EDGES}")
    if any(not (0 <= i < nv) or not (0 <= j < nv) or i == j for i, j in doc["edges"]):
        bad.append("edge index out of range")
    if any(len(f) < 3 or any(not (0 <= i < nv) for i in f) for f in doc["faces"]):
        bad.append("face index out of range or face with < 3 vertices")
    for k, v in doc["fields"].items():
        if len(v) != nf:
            bad.append(f"field {k} has {len(v)} values for {nf} faces")
        if not np.all(np.isfinite(v)):
            bad.append(f"field {k} not finite")
        if k not in doc["units"] or k not in doc["ranges"]:
            bad.append(f"field {k} without units or range")
    if "U_mag" not in doc["fields"]:
        bad.append("U_mag missing")
    return bad


# ------------------------------------------------------------------------------------------------
def plane_coords(doc, pts):
    """In-plane coordinates (s along the plane, z) of 3D points of the zone frame; also the signed distance to the plane.

    s runs along (n_y, -n_x, 0): +x for the vessel plane A (normal +y), downwind for the tower plane A."""
    pts = np.asarray(pts, float)
    o, n = np.array(doc["plane"]["origin"]), np.array(doc["plane"]["normal"])
    s_dir = np.array([n[1], -n[0], 0.0])
    d = (pts - o) @ n
    return np.stack([(pts - o) @ s_dir, pts[:, 2]], axis=1), d


def streamline_points(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    lines = d.get("lines") or d.get("streamlines")
    return d.get("frame"), [np.array(l["points"], float) for l in lines]


def check_streamlines(doc, frame, lines, band):
    """Fraction of the streamline points close to the plane (|d| < band) that fall inside a cut cell polygon."""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    verts = np.array(doc["vertices"])
    vp, _ = plane_coords(doc, verts)
    faces = doc["faces"]
    cen = np.array([vp[f].mean(axis=0) for f in faces])
    tree = cKDTree(cen)
    pts = np.concatenate(lines)
    xy, d = plane_coords(doc, pts)
    lo, hi = vp.min(0), vp.max(0)
    in_box = np.all((xy >= lo) & (xy <= hi), axis=1)  # points beyond the (cropped) slice cannot be tested
    near = (np.abs(d) < band) & in_box
    xy = xy[near]
    n_in = 0
    for p in xy:
        _, idx = tree.query(p, k=8)
        if any(Path(vp[faces[i]]).contains_point(p) for i in idx):
            n_in += 1
    return {"frame": frame, "n_points": int(len(pts)), "n_near_plane": int(near.sum()), "n_inside": n_in,
            "band_m": band, "n_outside_crop": int((~in_box).sum()), "bbox_points": [np.min(pts, 0).tolist(), np.max(pts, 0).tolist()]}


def check_planes(doc_a, doc_b):
    """Planes A and B must both contain the axis (a vertical line through the tower / vessel axis) and be perpendicular."""
    na, nb = np.array(doc_a["plane"]["normal"]), np.array(doc_b["plane"]["normal"])
    oa, ob = np.array(doc_a["plane"]["origin"]), np.array(doc_b["plane"]["origin"])
    perp = float(abs(na @ nb))
    axis_dist_a = float(abs((ob - oa) @ na))  # distance of B's origin (on the axis) to plane A
    axis_dist_b = float(abs((oa - ob) @ nb))
    return {"dot_normals": perp, "axis_to_plane_a": axis_dist_a, "axis_to_plane_b": axis_dist_b}


def preview_zone(zone, docs, wall, lines, path, title, note, fields):
    """Preview: row(s) of plane A and plane B (field colour, thin mesh lines, streamlines, wall outline), then wall elevation and
    plan view (wall section at mid height with the traces of A and B, which cross on the axis)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    tol_wall = 0.02 if zone == "vessel" else 0.6  # m, wall vertices this close to a plane are drawn as its outline
    wv = np.array(wall["vertices"])
    ext = {}
    for k, d in docs.items():
        vp, _ = plane_coords(d, np.array(d["vertices"]))
        ext[k] = np.array([vp.min(0), vp.max(0)])
    wa, wb = ext["a"][1][0] - ext["a"][0][0], ext["b"][1][0] - ext["b"][0][0]
    hz = max(ext["a"][1][1] - ext["a"][0][1], ext["b"][1][1] - ext["b"][0][1])
    n_rows = len(fields) + 1
    width_in = 20.0
    row_h = width_in * hz / (wa + wb) + 1.0
    fig = plt.figure(figsize=(width_in, row_h * n_rows), dpi=110)
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[wa, wb])

    def draw_slice(ax, d, key, name, cmap, with_lines):
        vp, _ = plane_coords(d, np.array(d["vertices"]))
        polys = [vp[f] for f in d["faces"]]
        lo, hi = d["ranges"][name]
        pc = PolyCollection(polys, array=np.array(d["fields"][name]), cmap=cmap, clim=(lo, hi), edgecolors="none", linewidths=0)
        ax.add_collection(pc)
        ax.add_collection(LineCollection(vp[np.array(d["edges"])], colors=(0, 0, 0, 0.5), linewidths=0.12))
        if with_lines:
            for p in lines:
                xy, _ = plane_coords(d, p)
                ax.plot(xy[:, 0], xy[:, 1], color="white", lw=1.2, alpha=0.8, zorder=3)
                ax.plot(xy[:, 0], xy[:, 1], color="#d6006f", lw=0.55, alpha=0.9, zorder=4)
        wxy, dist = plane_coords(d, wv)
        near = np.abs(dist) < tol_wall
        ax.scatter(wxy[near, 0], wxy[near, 1], s=1.2, c="white", edgecolors="none", zorder=5)
        e = ext[key]
        sp = e[1] - e[0]
        ax.set_xlim(e[0, 0] - 0.01 * sp[0], e[1, 0] + 0.01 * sp[0])
        ax.set_ylim(e[0, 1] - 0.01 * sp[1], e[1, 1] + 0.01 * sp[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("in-plane coordinate (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"{title}, plane {key.upper()}: {name}", fontsize=10)
        cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.01)
        cb.set_label(f"{name} ({d['units'][name]})")

    for r, (name, cmap) in enumerate(fields):
        draw_slice(fig.add_subplot(gs[r, 0]), docs["a"], "a", name, cmap, with_lines=True)
        draw_slice(fig.add_subplot(gs[r, 1]), docs["b"], "b", name, cmap, with_lines=True)
    # wall elevation, in the coordinates of plane A
    ax = fig.add_subplot(gs[n_rows - 1, 0])
    wp, _ = plane_coords(docs["a"], wv)
    ax.add_collection(LineCollection(wp[np.array(wall["edges"])], colors=(0.1, 0.1, 0.1, 0.5), linewidths=0.12))
    ax.autoscale_view()
    ax.set_xlim(wp[:, 0].min(), wp[:, 0].max())
    ax.set_ylim(wp[:, 1].min(), wp[:, 1].max())
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title}: wall ({len(wall['edges']):,} edges, {len(wall['faces']):,} faces), view along plane A normal", fontsize=10)
    ax.set_xlabel("in-plane coordinate of plane A (m)")
    ax.set_ylabel("z (m)")
    # plan view at mid height
    ax = fig.add_subplot(gs[n_rows - 1, 1])
    z0 = -3.0 if zone == "vessel" else wv[:, 2].min() + 60.0
    tol_z = 0.02 if zone == "vessel" else 1.0
    sel = np.abs(wv[:, 2] - z0) < tol_z
    ax.scatter(wv[sel, 0], wv[sel, 1], s=1.5, c="k", edgecolors="none")
    for key, col in (("a", "#d6006f"), ("b", "#0070c0")):
        d = docs[key]
        o, n = np.array(d["plane"]["origin"]), np.array(d["plane"]["normal"])
        t = np.array([n[1], -n[0], 0.0])
        rng = max(np.ptp(wv[sel, 0]), np.ptp(wv[sel, 1])) * 0.55
        pts = np.stack([o - t * rng, o + t * rng])
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.2, label=f"plane A" if key == "a" else "plane B")
    ax.plot([docs["a"]["plane"]["origin"][0]], [docs["a"]["plane"]["origin"][1]], "k+", ms=10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{title}: wall section at z = {z0:.1f} m, traces of planes A and B", fontsize=10)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.003, note, fontsize=8)
    fig.tight_layout(rect=(0, 0.012, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    global SKIP_FOAM
    argv = sys.argv[1:] if argv is None else argv
    args = [a for a in argv if not a.startswith("--")]
    SKIP_FOAM = "--skip-foam" in argv
    walls_only = "--walls-only" in argv
    zones = ["vessel", "tower"] if not args or args[0] == "all" else [args[0]]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    sys.path.insert(0, HERE)
    import export_mesh_walls as emw
    summary = {}
    for zone in zones:
        tower = tower_obj() if zone == "tower" else None
        wall, wex = emw.build_wall(zone, tower.to_site if tower else None)
        problems = emw.validate_wall(wall)
        if problems:
            raise SystemExit(f"{zone} wall: contract violations: {problems}")
        with open(os.path.join(OUT, f"{zone}_wall.json"), "w", encoding="utf-8") as fh:
            json.dump(wall, fh, separators=(",", ":"))
        print(zone, "wall edges", len(wall["edges"]), "faces", len(wall["faces"]), "real edges", wall["n_edges_real"])
        if walls_only:
            continue
        docs, exs, chks = {}, {}, {}
        sl_path = VESSEL_STREAMLINES if zone == "vessel" else TOWER_STREAMLINES
        frame, lines = streamline_points(sl_path)
        for plane in ("a", "b"):
            doc, ex = build_slice(zone, plane)
            problems = validate(doc)
            if problems:
                raise SystemExit(f"{zone} plane {plane}: contract violations: {problems}")
            suffix = "" if plane == "a" else "_b"
            with open(os.path.join(OUT, f"{zone}_slice{suffix}.json"), "w", encoding="utf-8") as fh:
                json.dump(doc, fh, separators=(",", ":"))
            if frame != doc["frame"]:
                raise SystemExit(f"{zone}: streamlines frame {frame} != slice frame {doc['frame']}")
            band = 0.25 if zone == "vessel" else 6.0
            chks[plane] = check_streamlines(doc, frame, lines, band)
            docs[plane], exs[plane] = doc, ex
            print(zone, plane, "edges", len(doc["edges"]), "faces", len(doc["faces"]), "vertices", len(doc["vertices"]), chks[plane])
        pchk = check_planes(docs["a"], docs["b"])
        title = "Vessel (simpleFoam)" if zone == "vessel" else "Cooling tower (towerFoam)"
        fields = [("U_mag", "turbo")] if zone == "vessel" else [("U_mag", "turbo"), ("T_c", "inferno")]
        note = (f"Magenta: existing streamlines of {os.path.relpath(sl_path, MAIN_TREE)} ({len(lines)} lines, frame {frame}) projected on "
                f"each plane; A: {chks['a']['n_inside']}/{chks['a']['n_near_plane']}, B: {chks['b']['n_inside']}/{chks['b']['n_near_plane']} "
                f"points near the plane (inside the exported extent) lie inside a cut cell. White dots: wall vertices on the plane.")
        preview_zone(zone, docs, wall, lines, os.path.join(OUT, f"{zone}_preview.png"), title, note, fields)
        summary[zone] = {"docs": docs, "exs": exs, "chks": chks, "pchk": pchk, "wall": wall, "wex": wex, "n_lines": len(lines),
                         "sl_path": sl_path}
    if summary:
        write_summary(summary)


def write_summary(summary):
    path = os.path.join(OUT, "summary.md")
    old = {}
    # keep the section of a zone that was not recomputed in this run
    if os.path.exists(path):
        cur = None
        for line in open(path, encoding="utf-8").read().splitlines():
            if line.startswith("## "):
                cur = line[3:].strip()
                old[cur] = []
            if cur:
                old[cur].append(line)
    sections = {}
    for zone, s in summary.items():
        da, db, wall, wex = s["docs"]["a"], s["docs"]["b"], s["wall"], s["wex"]
        ea, chk_a, chk_b, pchk = s["exs"]["a"], s["chks"]["a"], s["chks"]["b"], s["pchk"]
        rel = os.path.relpath(s["sl_path"], MAIN_TREE)
        lines = [f"## {zone}", "",
                 f"- Solver: {da['solver']}, solution time {ea['time']}; 3D mesh: {da['cells_total']:,} cells.",
                 f"- Frame `{da['frame']}` for all files (same as `{rel}`). Transform: {ea['transform_note']}.", ""]
        for key, doc, ex, chk, fname in (("A", da, ea, chk_a, f"{zone}_slice.json"), ("B", db, s["exs"]["b"], chk_b, f"{zone}_slice_b.json")):
            pl = doc["plane"]
            lines += [f"### Plane {key} (`{fname}`)", "",
                      f"- Plane: origin {np.round(pl['origin'], 3).tolist()}, normal {np.round(pl['normal'], 4).tolist()} (case plane offset "
                      f"{PLANE_EPS[zone]} m from the axis plane, which would run along cell faces).",
                      f"- Exported: {len(doc['edges']):,} edges (limit {MAX_EDGES:,}), {len(doc['faces']):,} faces (cut cells), "
                      f"{len(doc['vertices']):,} vertices.",
                      f"- Crop: {ex['crop_info']}.",
                      "- Fields (one value per cut cell, no interpolation): "
                      + ", ".join(f"{k} {doc['ranges'][k][0]:.3f} to {doc['ranges'][k][1]:.3f} {doc['units'][k]}" for k in doc["fields"])
                      + (". No T_c: the vessel case is incompressible simpleFoam, it solves no temperature" if zone == "vessel" else "") + ".",
                      f"- Streamline check: {s['n_lines']} existing lines ({chk['n_points']:,} points); {chk['n_inside']:,} of the "
                      f"{chk['n_near_plane']:,} points within {chk['band_m']} m of the plane (inside the exported extent; "
                      f"{chk['n_outside_crop']:,} points lie outside it) fall inside a cut cell.", ""]
        lines += [f"- Planes A and B: |n_A . n_B| = {pchk['dot_normals']:.1e} (perpendicular); the origin of B is {pchk['axis_to_plane_a']:.4f} m "
                  f"from plane A and the origin of A {pchk['axis_to_plane_b']:.4f} m from plane B (both planes contain the axis).", "",
                  f"### Wall (`{zone}_wall.json`)", "",
                  f"- Patches: {', '.join(wall['patches'])}; {wex['n_faces']:,} real boundary faces, {wex['n_vertices']:,} vertices.",
                  f"- Edges: {len(wall['edges']):,} exported (limit 80,000) out of {wall['n_edges_real']:,} real edges of those faces; "
                  f"{wall['edges_mode']}.",
                  f"- Bounding box: {np.round(wex['bbox'][0], 2).tolist()} to {np.round(wex['bbox'][1], 2).tolist()}.",
                  f"- Preview: `{zone}_preview.png` (planes A and B with mesh lines, field colour, streamlines and wall outline; wall "
                  f"elevation; plan view with the traces of A and B).", ""]
        sections[zone] = lines
    for zone in ("vessel", "tower"):
        if zone not in sections and zone in old:
            sections[zone] = old[zone]
    head = ["# Mesh slices and walls for the video (out/mesh/)", "",
            "Generated by `tools/export_mesh_slices.py` (and `tools/export_mesh_walls.py` for the walls). Slices: real cut cells of the "
            "3D OpenFOAM meshes, not decimated; the source cases are read only (postProcess -parallel on symlinked processor "
            "directories; walls read from constant/polyMesh).", ""]
    body = []
    for zone in ("vessel", "tower"):
        if zone in sections:
            body += sections[zone]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(head + body) + "\n")


if __name__ == "__main__":
    main()
