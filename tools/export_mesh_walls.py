"""Wall surface meshes of the CFD cases for the video: out/mesh/{vessel,tower}_wall.json (kind "wall").

Used by tools/export_mesh_slices.py (python tools/export_mesh_slices.py runs slices A, B and walls); can also be run alone:

    .venv/bin/python tools/export_mesh_walls.py [vessel|tower|all]

The boundary faces come straight from constant/polyMesh of the solved case (binary or ascii), read with numpy (no OpenFOAM run):
    vessel: patch `walls` (the whole fluid-domain wall of simpleFoam: vessel shell, nozzles, core barrel, plates, core boundary;
            the inlet_* / outlet_* patches are the open ends of the nozzles and are not walls)
    tower:  patch `tower_shell` (one side of the baffle shell; `tower_shell_back` is its mirror side, `ground`, `inlet`, `outlet`,
            `lateral`, `top` are not exported)
Faces are the real boundary faces. When the real edge set exceeds MAX_WALL_EDGES, the exported `edges` are a subset of the real edges
(never new geometry): the faces are agglomerated into patches by 3D voxels of size h (connected faces only), and the edges kept are
the borders between patches, the feature edges (dihedral angle above FEATURE_DEG) and the patch borders. h is the smallest value
that fits the edge limit. `faces` stays complete, so the surface itself is not coarsened; `face_cluster` gives the patch id of each
face. This is stated in `edges_mode` of the json and in summary.md.
"""
import json
import os
import re
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAX_WALL_EDGES = 80000
FEATURE_DEG = 40.0

WALL_SPECS = {
    "vessel": {"case": "/home/user/Projects/pwr-loop-3d-wk-cfd/cfd/case", "patches": ["walls"], "solver": "simpleFoam",
               "frame": "geometry.json", "digits": 4},
    "tower": {"case": "/home/user/Projects/pwr-plant-3d-wk-tower/cfd_tower/case", "patches": ["tower_shell"],
              "solver": "towerFoam", "frame": "site", "digits": 3},
}


# ------------------------------------------------------------------------------------------------
# polyMesh reading (points, faces, boundary), ascii or binary
def _header(raw):
    head = raw[:3000].decode("latin1")
    binary = re.search(r"format\s+binary", head) is not None
    m = re.search(r"label=(\d+);scalar=(\d+)", head)
    return binary, (int(m.group(1)) if m else 32), (int(m.group(2)) if m else 64)


def read_points(case):
    raw = open(os.path.join(case, "constant", "polyMesh", "points"), "rb").read()
    binary, _, sbits = _header(raw)
    m = re.search(rb"\n(\d+)\n\(", raw)
    n, s = int(m.group(1)), m.end()
    if binary:
        dt = "<f8" if sbits == 64 else "<f4"
        return np.frombuffer(raw[s:s + n * 3 * np.dtype(dt).itemsize], dtype=dt).reshape(n, 3).astype(float)
    body = raw[s:].split(b"\n)\n")[0].replace(b"(", b" ").replace(b")", b" ")
    return np.array(body.split(), float).reshape(n, 3)


def read_faces(case):
    """(offsets (nFaces+1), labels) of the compact face list."""
    raw = open(os.path.join(case, "constant", "polyMesh", "faces"), "rb").read()
    binary, lbits, _ = _header(raw)
    if not binary:
        raise SystemExit("ascii faces file not supported (both cases are binary)")
    dt = "<i4" if lbits == 32 else "<i8"
    isz = np.dtype(dt).itemsize
    m = re.search(rb"\n(\d+)\n\(", raw)
    n, s = int(m.group(1)), m.end()
    off = np.frombuffer(raw[s:s + isz * n], dtype=dt)
    m2 = re.compile(rb"\)\s*\n\s*(\d+)\n\(").search(raw, s + isz * n)
    k, s3 = int(m2.group(1)), m2.end()
    return off.astype(np.int64), np.frombuffer(raw[s3:s3 + isz * k], dtype=dt).astype(np.int64)


def read_boundary(case):
    text = open(os.path.join(case, "constant", "polyMesh", "boundary"), encoding="ascii").read()
    out = {}
    for m in re.finditer(r"\n\s*(\w+)\s*\{([^}]*)\}", text):
        body = m.group(2)
        nf, sf = re.search(r"nFaces\s+(\d+)", body), re.search(r"startFace\s+(\d+)", body)
        if nf and sf:
            out[m.group(1)] = (int(sf.group(1)), int(nf.group(1)))
    return out


# ------------------------------------------------------------------------------------------------
def patch_faces(case, patches):
    """Real boundary faces of the named patches: (vertices (n,3), flat labels, face offsets), vertices compacted."""
    pts = read_points(case)
    off, lab = read_faces(case)
    bnd = read_boundary(case)
    ids = np.concatenate([np.arange(bnd[p][0], bnd[p][0] + bnd[p][1]) for p in patches])
    sizes = off[ids + 1] - off[ids]
    starts = off[ids]
    flat = np.concatenate([lab[a:a + s] for a, s in zip(starts.tolist(), sizes.tolist())])
    used, inv = np.unique(flat, return_inverse=True)
    f_off = np.concatenate([[0], np.cumsum(sizes)])
    return pts[used], inv.astype(np.int64), f_off


def face_edges(flat, f_off):
    """All (a, b, face) half-edges of the polygons, with a < b."""
    n_f = len(f_off) - 1
    fid = np.repeat(np.arange(n_f), np.diff(f_off))
    nxt = np.arange(len(flat)) + 1
    last = f_off[1:] - 1
    nxt[last] = f_off[:-1]
    a, b = flat, flat[nxt]
    return np.minimum(a, b), np.maximum(a, b), fid


def face_normals(verts, flat, f_off):
    """Unit normals (Newell) and centroids of the polygons."""
    n_f = len(f_off) - 1
    fid = np.repeat(np.arange(n_f), np.diff(f_off))
    nxt = np.arange(len(flat)) + 1
    nxt[f_off[1:] - 1] = f_off[:-1]
    p, q = verts[flat], verts[flat[nxt]]
    cr = np.cross(p, q)
    nrm = np.zeros((n_f, 3))
    np.add.at(nrm, fid, cr)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(ln, 1e-30)
    cen = np.zeros((n_f, 3))
    np.add.at(cen, fid, p)
    cen /= np.diff(f_off)[:, None]
    return nrm, cen


def edge_table(verts, flat, f_off):
    """Unique edges with their incident faces: keys sorted, (ea, eb, f1, f2) with f2 = -1 for a border edge (>2 faces: first two)."""
    a, b, fid = face_edges(flat, f_off)
    n = len(verts)
    key = a * n + b
    order = np.argsort(key, kind="stable")
    key, a, b, fid = key[order], a[order], b[order], fid[order]
    first = np.concatenate([[True], key[1:] != key[:-1]])
    idx = np.nonzero(first)[0]
    cnt = np.diff(np.concatenate([idx, [len(key)]]))
    f1 = fid[idx]
    f2 = np.where(cnt >= 2, fid[np.minimum(idx + 1, len(key) - 1)], -1)
    return a[idx], b[idx], f1, f2, cnt


def agglomerate(cen, f1, f2, h):
    """Cluster id per face: connected faces (through shared edges) lying in the same voxel of size h."""
    n_f = len(cen)
    vox = np.floor(cen / h).astype(np.int64)
    vox -= vox.min(axis=0)
    vkey = (vox[:, 0] * (vox[:, 1].max() + 1) + vox[:, 1]) * (vox[:, 2].max() + 1) + vox[:, 2]
    ok = (f2 >= 0) & (vkey[np.maximum(f1, 0)] == vkey[np.maximum(f2, 0)])
    g = coo_matrix((np.ones(ok.sum()), (f1[ok], f2[ok])), shape=(n_f, n_f))
    return connected_components(g, directed=False)[1]


def select_edges(verts, flat, f_off, limit=MAX_WALL_EDGES):
    """Return (edges (m,2), face_cluster or None, mode text, n_real_edges, h)."""
    ea, eb, f1, f2, cnt = edge_table(verts, flat, f_off)
    n_real = len(ea)
    if n_real <= limit:
        return np.stack([ea, eb], axis=1), None, "all real edges of the exported faces", n_real, None
    nrm, cen = face_normals(verts, flat, f_off)
    two = f2 >= 0
    cosd = np.ones(len(ea))
    cosd[two] = np.einsum("ij,ij->i", nrm[f1[two]], nrm[f2[two]])
    feature = (~two) | (cosd < np.cos(np.radians(FEATURE_DEG)))

    def pick(h):
        cl = agglomerate(cen, f1, f2, h)
        keep = feature | (cl[f1] != cl[np.maximum(f2, 0)])
        return keep, cl

    lo, hi = 0.02, 2.0  # h in metres: smallest h with at most `limit` edges (edge count falls as h grows)
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        if pick(mid)[0].sum() > limit:
            lo = mid
        else:
            hi = mid
    keep, cl = pick(hi)
    mode = (f"subset of the real edges ({int(keep.sum()):,} of {n_real:,}): borders between patches of connected faces grouped by "
            f"voxels of {hi:.3f} m, feature edges (dihedral > {FEATURE_DEG:g} deg) and open borders; `faces` is complete and "
            f"`face_cluster` gives the patch of each face")
    _, cl = np.unique(cl, return_inverse=True)
    return np.stack([ea[keep], eb[keep]], axis=1), cl, mode, n_real, hi


def build_wall(zone, tower_to_site=None):
    spec = WALL_SPECS[zone]
    case = spec["case"]
    verts, flat, f_off = patch_faces(case, spec["patches"])
    edges, cluster, mode, n_real, h = select_edges(verts, flat, f_off)
    # drop vertices not used by faces or kept edges (all are used by faces); express faces as lists
    faces = [flat[f_off[i]:f_off[i + 1]].tolist() for i in range(len(f_off) - 1)]
    out_v = tower_to_site(verts) if tower_to_site is not None else verts
    with open(os.path.join(case, "constant", "polyMesh", "owner"), "rb") as fh:
        n_cells = int(fh.read(2000).decode("ascii", "ignore").split("nCells:")[1].split()[0])
    doc = {"zone": zone, "frame": spec["frame"], "kind": "wall", "solver": spec["solver"], "cells_total": n_cells,
           "patches": spec["patches"], "vertices": np.round(out_v, spec["digits"]).tolist(),
           "edges": edges.tolist(), "faces": faces, "edges_mode": mode, "n_edges_real": int(n_real)}
    if cluster is not None:
        doc["face_cluster"] = cluster.tolist()
    extras = {"h": h, "n_faces": len(faces), "n_vertices": len(verts), "bbox": [out_v.min(0).tolist(), out_v.max(0).tolist()]}
    return doc, extras


def validate_wall(doc):
    bad = []
    for k in ("zone", "frame", "kind", "solver", "cells_total", "patches", "vertices", "edges", "faces"):
        if k not in doc:
            bad.append(f"missing key {k}")
    if bad:
        return bad
    nv = len(doc["vertices"])
    if doc["kind"] != "wall":
        bad.append("kind != wall")
    if len(doc["edges"]) > MAX_WALL_EDGES:
        bad.append(f"{len(doc['edges'])} edges > {MAX_WALL_EDGES}")
    e = np.array(doc["edges"])
    if e.size and (e.min() < 0 or e.max() >= nv or np.any(e[:, 0] == e[:, 1])):
        bad.append("edge index out of range")
    if any(len(f) < 3 or min(f) < 0 or max(f) >= nv for f in doc["faces"]):
        bad.append("face index out of range")
    return bad


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import export_mesh_slices as ems
    ems.main(["--walls-only"] + sys.argv[1:2])
