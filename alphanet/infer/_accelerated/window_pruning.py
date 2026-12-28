"""Optional pruning of the outer windows for a finite-range site potential.

Choose one periodic image of every owner around the nominal center of its
window. The resulting Cartesian box encloses every such owner. A necessary
condition for a path of length L with edge distances below r is that the
endpoint is within L*r of some periodic image of this box. Requiring a row
for the first L-1 steps, and only a sender on the last, saves both coordinates
and CSR entries. The model still sees the exact original box and coordinates.
"""

import numpy as np

CHUNK = 131072


def prune(x, box, center, ids, owners, send_radius, row_radius):
    if not 0 < owners <= len(ids) or not 0 < row_radius < send_radius:
        raise ValueError("Invalid staging layout")
    if len(ids) == owners:
        return ids, owners
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    magnitude = max(float(box.max()), float(np.max(np.abs(center))), 1.0)
    for k in range(0, owners, CHUNK):
        data = x[ids[k : min(owners, k + CHUNK)]]
        magnitude = max(magnitude, float(np.abs(data).max()))
        delta = data.astype(np.float64, copy=False)
        delta -= center
        delta -= np.rint(delta / box) * box
        lo = np.minimum(lo, delta.min(axis=0))
        hi = np.maximum(hi, delta.max(axis=0))
    center = center + 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    prefix = [ids[:owners]]
    outer = []
    for k in range(owners, len(ids), CHUNK):
        group = ids[k : k + CHUNK]
        delta = x[group].astype(np.float64, copy=False)
        tol = 1.0e-7 + 128.0 * np.finfo(np.float64).eps * max(magnitude, float(np.abs(delta).max()))
        delta -= center
        delta -= np.rint(delta / box) * box
        np.abs(delta, out=delta)
        delta -= half
        np.maximum(delta, 0.0, out=delta)
        dist2 = np.einsum("ij,ij->i", delta, delta)
        near = dist2 <= (row_radius + tol) ** 2
        include = dist2 <= (send_radius + tol) ** 2
        prefix.append(group[near])
        outer.append(group[include & ~near])
    return np.concatenate(prefix + outer), sum(map(len, prefix))
