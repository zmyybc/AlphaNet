"""Independent AlphaNet native cross-check on the initial rattled diamond crystal.

No CUDA cell list, GPU8 BFS kernels, compressed basis, optimized phase, custom
backward, polynomial or table is used. Enumerate the periodic diamond stencil
on CPU and prove it is complete by comparing the maximum actual displacement
to the gap on both sides of the cutoff. Refuse any frame that fails this test.

Run via scripts/benchmark_domains.py --external --mode native
--engine _accelerated.crystal_reference:CrystalCheck --options '{"side":9}' --repeat 108 --steps 0.
This reference is only for the specified cubic 28-neighbour Si benchmark.
"""

import copy
import itertools
import math
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

# Conventional diamond basis on the integer mesh a/4. Its ordering is immaterial.
FCC = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]], dtype=np.int64)
BASIS = np.concatenate((FCC, FCC + 1), axis=0)


def stencil(a, cutoff):
    if not (a > cutoff > 0):
        raise ValueError("Expected a diamond lattice with a > cutoff")
    # Include two complete surrounding cells to measure the next shell gap.
    # Other offsets have at least one Cartesian separation >= 2.25*a.
    offsets = np.array(list(itertools.product(range(-2, 3), repeat=3)), dtype=np.int64)
    lattice = (4 * offsets[:, None, :] + BASIS[None, :, :]).reshape(-1, 3)
    near, far = 0.0, math.inf
    neighbors = []
    for p in BASIS:
        dist = np.linalg.norm(lattice - p, axis=1) * (a / 4)
        keep = (dist > 0) & (dist < cutoff)
        if np.count_nonzero(keep) != 28:
            raise ValueError("Expected exactly 28 edges per ideal diamond atom")
        near = max(near, float(dist[keep].max()))
        far = min(far, float(dist[~keep & (dist > 0)].min()))
        q = np.flatnonzero(keep)
        neighbors.append(np.column_stack((offsets[q // 8], q % 8)))
    return np.stack(neighbors), near, far


def flat(coords, r):
    x, y, z, b = coords.T
    return ((x * r + y) * r + z) * 8 + b


def coords(ids, r):
    return np.stack((ids // (8 * r * r), ids // (8 * r) % r, ids // 8 % r, ids % 8), axis=-1)


def make_plan(r, side, neighbors, depth=4):
    if r < 3 or r % side or not 1 <= side <= r:
        raise ValueError("Use a repeat >=3 divisible by the reference subcell side")
    c = np.indices((side, side, side, 8), dtype=np.int64).reshape(4, -1).T
    core = flat(c, r)
    lookup = np.full(8 * r**3, -1, dtype=np.int32)
    lookup[core] = np.arange(len(core), dtype=np.int32)
    parts, keys, counts = [], [core], [len(core)]
    for ring in range(depth + 2):
        centers = coords(keys[-1], r)
        send = neighbors[centers[:, 3]]
        send[:, :, :3] = (send[:, :, :3] + centers[:, None, :3]) % r
        dest = flat(send.reshape(-1, 4), r)
        new = np.unique(dest[lookup[dest] < 0])
        lookup[new] = counts[-1] + np.arange(len(new), dtype=np.int32)
        keys.append(new)
        counts.append(counts[-1] + len(new))
        parts.append(lookup[dest])
    sender = np.concatenate(parts).astype(np.int64)
    target = np.repeat(np.arange(counts[-2]), 28)
    if len(sender) != len(target) or sender.min() < 0:
        raise RuntimeError("Invalid diamond stencil expansion")
    return coords(np.concatenate(keys), r), np.stack((sender, target)), counts


@torch.no_grad()
def assign(x, a, r):
    p = torch.round(x * (4 / a))
    displacement = float(torch.linalg.vector_norm(x - p * (a / 4), dim=1).amax())
    q = p.long() % (4 * r)
    tags = torch.full((64,), -1, dtype=torch.long, device=q.device)
    codes = torch.as_tensor(BASIS, device=q.device)
    tags[codes[:, 0] * 16 + codes[:, 1] * 4 + codes[:, 2]] = torch.arange(8, device=q.device)
    b = tags[(q[:, 0] % 4) * 16 + (q[:, 1] % 4) * 4 + q[:, 2] % 4]
    if int(b.min()) < 0:
        raise ValueError("Not a diamond configuration")
    owner = (((q[:, 0] // 4) * r + q[:, 1] // 4) * r + q[:, 2] // 4) * 8 + b
    if not bool((torch.bincount(owner, minlength=len(x)) == 1).all()):
        raise ValueError("Every ideal site must have exactly one owner")
    permutation = torch.empty_like(owner)
    permutation[owner] = torch.arange(len(x), device=q.device)
    return displacement, owner, permutation


class ScalarTiles(nn.Module):
    def __init__(self, fn, end, tile):
        super().__init__()
        self.fn, self.end, self.tile = fn, end, tile

    def forward(self, x):
        # No message reads descriptors beyond this edge prefix. Checkpoint
        # only the wide SiLU intermediates within the active prefix.
        out = [
            checkpoint(self.fn, t, use_reentrant=False, preserve_rng_state=False)
            for t in x[: self.end].split(self.tile)
        ]
        y = torch.cat(out, dim=0)
        if len(y) < len(x):
            y = torch.cat((y, y.new_zeros(len(x) - len(y), *y.shape[1:])), dim=0)
        return y


class ReadCore(nn.Module):
    def __init__(self, fn, n):
        super().__init__()
        self.fn, self.n = fn, n

    def forward(self, x):
        # Non-owner readouts reduce to constant species offsets. They do not
        # contribute to dE/dr. Keep only real owners in the assembled energy.
        return torch.nn.functional.pad(self.fn(x[: self.n]), (0, 0, 0, len(x) - self.n))


class LayerPrefix(nn.Module):
    def __init__(self, fn, end, recompute):
        super().__init__()
        self.fn, self.end, self.recompute = fn, end, recompute

    def forward(self, s, v, edges, radial, weight, direction, rope, mask):
        n = self.end
        args = (
            s,
            v,
            edges[:, :n],
            radial[:n],
            weight[:n],
            direction[:n],
            rope,
            mask[:n] if mask is not None else None,
        )
        if self.recompute:
            return checkpoint(self.fn, *args, use_reentrant=False, preserve_rng_state=False)
        return self.fn(*args)


def native_copy(m, counts, tile, remat):
    w = copy.deepcopy(m).requires_grad_(False).eval()
    depth = len(w.message_layers)
    w.lin = ScalarTiles(w.lin, counts[depth - 1] * 28, tile)
    for k in range(depth):
        w.message_layers[k] = LayerPrefix(w.message_layers[k], counts[depth - k - 1] * 28, k < remat)
    w.last_layer = ReadCore(w.last_layer, counts[0])
    w.last_layer_quantum = ReadCore(w.last_layer_quantum, counts[0])
    return w.eval()


class CrystalCheck:
    def __init__(self, block=5832, verbose=False, side=None, tile=32768, remat=4):
        self.side = side if side is not None else round((block / 8) ** (1 / 3))
        if self.side < 1 or tile <= 0 or not 0 <= remat <= 4:
            raise ValueError("Invalid reference memory settings")
        self.tile, self.remat, self.verbose = tile, remat, verbose

    @torch.no_grad()
    def __call__(self, m, z, x, box):
        start = time.perf_counter()
        n, device = len(z), m.a.device
        r = round((n / 8) ** (1 / 3))
        if (
            8 * r**3 != n
            or not np.all(np.asarray(z) == 14)
            or len(m.message_layers) != 4
            or not np.allclose(box, box[0], rtol=0, atol=1.0e-9)
            or getattr(m, "_fast_mode", None)
            or m.training
        ):
            raise ValueError("Use native AlphaNet and a complete cubic diamond Si crystal")
        a = float(box[0]) / r
        xyz = torch.as_tensor(x, device=device, dtype=torch.float64)
        displacement, owner, order = assign(xyz, a, r)
        stencil28, near, far = stencil(a, float(m.cutoff))
        margin = min(m.cutoff - near, far - m.cutoff) - 2 * displacement
        if not margin > 1.0e-7:
            raise ValueError("Cannot prove unchanged ideal graph for this displacement")
        pos, pairs, counts = make_plan(r, self.side, stencil28)
        w = native_copy(m, counts, self.tile, self.remat)
        p = torch.as_tensor(pos, device=device, dtype=torch.long)
        edges = torch.as_tensor(pairs, device=device, dtype=torch.long)
        j, i = edges
        species = torch.full((len(p),), 14, device=device, dtype=torch.long)
        xyz = xyz[order]
        del order
        size = float(box[0])
        site = xyz.new_empty(n)
        force = torch.zeros_like(xyz)
        virial = xyz.new_zeros(3, 3)
        total = (r // self.side) ** 3
        self.halo_ratio = len(p) / counts[0] - 1.0
        self.dimensions = [n, n, n * 28]
        plan_s = time.perf_counter() - start
        report = start
        for idx, (u, v, t) in enumerate(itertools.product(range(0, r, self.side), repeat=3), 1):
            ids = ((((p[:, 0] + u) % r) * r + (p[:, 1] + v) % r) * r + (p[:, 2] + t) % r) * 8 + p[:, 3]
            q = xyz[ids]
            rij = q[j] - q[i]
            rij -= torch.round(rij / size) * size
            data = dict(
                positions=q.to(m.a.dtype),
                vectors=rij.to(m.a.dtype),
                node_attrs=species,
                edge_index=edges,
                natoms=(len(q), len(q)),
            )
            with torch.enable_grad():
                _, e, g = w(data)
            site[ids[: counts[0]]] = e[: counts[0]].detach().double()
            dg = g.double()
            force.index_add_(0, ids[i], dg)
            force.index_add_(0, ids[j], dg, alpha=-1.0)
            virial.addmm_(rij.T, dg, alpha=-1.0)
            del data, e, g, rij, q, dg, ids
            if idx == total or self.verbose and (idx == 1 or time.perf_counter() - report > 45):
                torch.cuda.synchronize()
                report = time.perf_counter()
                rec = dict(
                    stage=f"native crystal {idx}/{total}",
                    sec=report - start,
                    plan_s=plan_s,
                    near_A=near,
                    far_A=far,
                    max_displacement_A=displacement,
                    cutoff_margin_A=margin,
                    counts=counts,
                    peak_edges=len(i),
                    tile=self.tile,
                    remat=self.remat,
                    halo_ratio=self.halo_ratio,
                    gpu_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                )
                if self.verbose:
                    print("STAGE", rec, flush=True)
                self.profile = [rec]
        return site[owner].cpu().numpy(), force[owner].cpu().numpy(), virial.cpu().numpy()
