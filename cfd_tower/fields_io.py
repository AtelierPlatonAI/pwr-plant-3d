"""Read the internal fields of a decomposed OpenFOAM case (ascii or binary), latest time, all processors."""
import glob
import os
import re

import numpy as np

from common import CASE


def read_internal(path, n_cells=None):
    raw = open(path, "rb").read()
    head = raw[:3000]
    binary = re.search(rb"format\s+binary", head) is not None
    m = re.search(rb"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(", raw)
    if m is None:
        m2 = re.search(rb"internalField\s+uniform\s+([^;]+);", raw)
        if m2 is None or n_cells is None:
            raise ValueError(f"{path}: no internalField")
        vals = np.array(m2.group(1).replace(b"(", b" ").replace(b")", b" ").split(), dtype=float)
        return np.tile(vals, (n_cells, 1)) if len(vals) == 3 else np.full(n_cells, vals[0])
    width = 3 if m.group(1) == b"vector" else 1
    n = int(m.group(2))
    start = m.end()
    if binary:
        data = np.frombuffer(raw[start:start + 8 * n * width], dtype="<f8")
    else:
        body = raw[start:start + 60 * n * width + 1000].replace(b"(", b" ").replace(b")", b" ")
        data = np.array(body.split()[:n * width], dtype=float)
    return data.reshape(n, 3) if width == 3 else data


def latest_time():
    names = [os.path.basename(d) for d in glob.glob(os.path.join(CASE, "processor0", "[0-9]*"))]
    names = [n for n in names if float(n) > 0]
    if not names:
        raise RuntimeError("no solution time in the processor directories")
    return max(names, key=float)


def load(fields=("C", "V", "U", "T", "qv", "ql", "qt", "p", "nut", "k")):
    """dict name -> (n_cells[, 3]) array over all processors; also 'time'."""
    t = latest_time()
    out = {"time": t}
    procs = sorted(glob.glob(os.path.join(CASE, "processor[0-9]*")), key=lambda p: int(p.split("processor")[-1]))
    ncell = [len(read_internal(os.path.join(p, t, "C"))) for p in procs]
    for f in fields:
        out[f] = np.concatenate([read_internal(os.path.join(p, t, f), n) for p, n in zip(procs, ncell)], axis=0)
    return out
