"""Single-rank, layer-by-layer AlphaNet inference with one CUDA device.

Each block owns complete incoming edge lists. Sender-only halos are gathered
from a completed previous layer. Transpose exchanges add all contributions.
No truncation, approximate boundary conditions or reuse of old MD states.
"""

import resource
import time
from dataclasses import dataclass

import numpy as np
import torch

from alphanet.infer._accelerated.hermite import lookup
from alphanet.infer._accelerated.tiled_message import tiled_layer
from alphanet.infer.fast_mliap import _node_update, _weights
from alphanet.models.alphanet import scatter
from alphanet.models.moment import has_moments, torch_moment
from alphanet.models.phase import envelope as cutoff_envelope
from alphanet.models.phase import weight_sum


@dataclass
class Block:
    a: int
    b: int
    lo: int
    hi: int
    halo: torch.Tensor
    edges: torch.Tensor

    def read(self, buf, device, halo=True):
        core = buf[self.a : self.b].to(device)
        if halo and len(self.halo):
            fringe = torch.index_select(buf, 0, self.halo).to(device)
            return torch.cat((core, fringe), 0)
        return core

    def add(self, buf, grad):
        c = self.b - self.a
        src = grad.detach().cpu()
        buf[self.a : self.b].add_(src[:c])
        if len(src) > c:
            buf.index_add_(0, self.halo, src[c:])


def partition(n, edges, block):
    j, i = edges
    perm = None
    if (i[1:] < i[:-1]).any():
        perm = np.argsort(i, kind="stable")
        i, j = i[perm], j[perm]
    bounds = np.arange(0, n, block)
    ptr = np.searchsorted(i, np.append(bounds, n))
    lut = np.empty(n, dtype=np.int32)
    blocks = []
    for a, lo, hi in zip(bounds.tolist(), ptr[:-1].tolist(), ptr[1:].tolist()):
        b = min(a + block, n)
        outside = j[lo:hi]
        halo = np.unique(outside[(outside < a) | (outside >= b)])
        lut[a:b] = np.arange(b - a, dtype=np.int32)
        lut[halo] = np.arange(b - a, b - a + len(halo), dtype=np.int32)
        pair = np.empty((2, hi - lo), dtype=np.int32)
        pair[0] = lut[outside]
        np.subtract(i[lo:hi], a, out=pair[1])
        blocks.append(
            Block(
                a,
                b,
                lo,
                hi,
                torch.from_numpy(halo.astype(np.int64, copy=False)),
                torch.from_numpy(pair),
            )
        )
    return blocks, perm


def _leaves(block, state, device, grad):
    return tuple(
        block.read(t, device, idx < 3).detach().requires_grad_(grad) for idx, t in enumerate(state)
    )


def _message(model, k, z, c, edges, r, dist, sij, state):
    x = state[0]
    i = edges[1]
    width = getattr(model, "phase_width", 0.0)
    bounds = cutoff_envelope(dist, model.cutoff, width, torch, getattr(model, "cinf", False))[:, None]
    direction = r / (dist[:, None] + model.eps)
    smooth = getattr(model, "smooth_cutoff", False)
    if smooth:
        count = weight_sum(
            scatter(bounds, i, dim=0, dim_size=c),
            model.eps,
            width,
            torch,
            getattr(model, "cinf", False),
        )
        mean = scatter(r * bounds, i, dim=0, dim_size=c) / count
    else:
        mean = scatter(r, i, dim=0, dim_size=c, reduce="mean")
    cross = torch.cross(r, mean[i], dim=-1)
    frame = torch.stack((direction, cross, torch.cross(direction, cross, dim=-1)), -1)
    radial = lookup(model, dist, 176, 8)
    reduced = lookup(model, dist, 184, 32)
    weight = _weights(model, sij, frame, edges, bounds, None, radial, reduced)
    if not k:
        v, phase = x.new_zeros(len(x), 3, model.hidden_channels), None
        qr, qi = (model.z_emb_ln(model.z_emb(z)) @ model.kernel1).chunk(2, -1)
    else:
        v, phase, qr, qi = state[1:]
    rope, ds, dv = tiled_layer(
        model.message_layers[k],
        x,
        v,
        edges,
        radial,
        weight,
        direction,
        phase,
        bounds if smooth else None,
        0,
        False,
    )
    s, v, qr, qi = _node_update(
        model.FTEs[k],
        model.kernels_real[k],
        model.kernels_imag[k],
        model.eps,
        x[:c] + ds[:c],
        v[:c] + dv[:c],
        qr,
        qi,
    )
    return s, v, rope[:c], qr, qi


def _chunk(model, block, z, vectors, k, state, sij, prev, dsij, dr, upstream, result):
    device = model.a.device
    c = block.b - block.a
    reverse = dr is not None
    last = k == len(model.message_layers) - 1
    edges = block.edges.to(device=device, dtype=torch.long)
    r = vectors[block.lo : block.hi].to(device=device, dtype=torch.float32).requires_grad_(reverse)
    dist = r.norm(dim=1)
    inputs = _leaves(block, state, device, reverse)
    if k == -2:
        species = block.read(z, device)
        z0 = model.z_emb_ln(model.z_emb(species))
        hidden = lookup(model, dist, 0, 176)
        out = (model.neighbor_emb(species, z0, edges, hidden, True)[:c],)
    elif k == -1:
        direction = r / (dist[:, None] + model.eps)
        hidden = lookup(model, dist, 0, 176)
        out = (model.S_vector(inputs[0], direction.unsqueeze(-1), edges, hidden, True)[:c],)
    else:
        local = block.read(sij, device).detach().requires_grad_(reverse)
        species = block.read(z, device, False) if k == 0 or last else None
        out = _message(model, k, species, c, edges, r, dist, local, inputs)
        if last:
            s, _, _, qr, qi = out
            head = model.last_layer(s) + model.last_layer_quantum(torch.cat((qr, qi), -1)) / model.chi1
            energy = model.a[species] * head.squeeze(-1) + model.b[species]
            if has_moments(model):
                energy = energy + torch_moment(model, r, dist, edges[1], c)
            result[block.a : block.b].copy_(energy.detach())
    if not reverse:
        if result is None:
            result = tuple(
                torch.empty((len(z), *t.shape[1:]), dtype=t.dtype, device="cpu") for t in out
            )
        for dest, src in zip(result, out):
            dest[block.a : block.b].copy_(src)
        return result
    targets = (r, *inputs, local) if k >= 0 else (r, *inputs)
    if last:
        grads = torch.autograd.grad(energy.sum(), targets)
    else:
        grad_out = tuple(block.read(g, device, False) for g in upstream)
        grads = torch.autograd.grad(out, targets, grad_out)
    dr[block.lo : block.hi].add_(grads[0].cpu())
    for dest, src in zip(prev, grads[1:]):
        block.add(dest, src)
    if k >= 0:
        block.add(dsij, grads[-1])
    return result


class LayerEngine:
    def __init__(self, block=16384, verbose=False):
        if block <= 0:
            raise ValueError("Block size must be positive")
        self.block, self.verbose = block, verbose
        self.profile = []

    @torch.no_grad()
    def __call__(self, model, z, edges, vectors):
        if not (
            hasattr(model, "_radial_table")
            and model.hidden_channels == 176
            and model._fast_mode == "fp3"
            and not model.training
        ):
            raise ValueError("LayerEngine requires frozen AlphaNet with fp3+rank+lut")
        start = time.perf_counter()
        n = len(z)
        blocks, perm = partition(n, edges, self.block)
        if any(b.lo == b.hi for b in blocks):
            from alphanet.infer._accelerated.isolated import skip_empty

            del blocks, perm
            return skip_empty(self, model, z, edges, vectors)
        vec = torch.from_numpy(np.asarray(vectors) if perm is None else np.asarray(vectors)[perm])
        species = torch.from_numpy(z)
        if not len(vec):
            raise ValueError("At least one edge is required")
        self.profile = []

        def log(name, t0, done=True):
            t = time.perf_counter()
            row = dict(
                stage=name,
                sec=round(t - t0, 4),
                elapsed=round(t - start, 4),
                rss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
                gpu_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            if done:
                self.profile.append(row)
            if self.verbose:
                print("STAGE", row, flush=True)
            return t

        self.halo_ratio = sum(len(b.halo) for b in blocks) / n
        log(f"map {len(blocks)} blocks, halo/core={self.halo_ratio:.4f}", start)
        depth = len(model.message_layers)
        sij = dsij = dr = upstream = None
        states = {}
        for k in range(-2, depth - 1):
            t0 = report = time.perf_counter()
            state = () if k == -2 else states[max(k, 0)]
            result = None
            for j, b in enumerate(blocks):
                result = _chunk(model, b, species, vec, k, state, sij, (), None, None, None, result)
                if time.perf_counter() - report > 25:
                    report = log(f"F{k} {j + 1}/{len(blocks)}", t0, False)
            if k == -1:
                (sij,) = result
            else:
                states[max(k + 1, 0)] = result
            log(f"F{k}", t0)
        del result, state
        energy = torch.empty(n, dtype=torch.float64)
        dr = torch.zeros_like(vec, dtype=torch.float64)
        dsij = torch.zeros_like(sij)
        for k in range(depth - 1, -3, -1):
            t0 = report = time.perf_counter()
            if k >= 0:
                state = states.pop(k)
                prev = tuple(torch.zeros_like(t) for t in state)
            elif k == -1:
                prev, upstream = upstream, (dsij,)
            else:
                state, prev = (), ()
            with torch.enable_grad():
                for j, b in enumerate(blocks):
                    _chunk(model, b, species, vec, k, state, sij, prev, dsij, dr, upstream, energy)
                    if time.perf_counter() - report > 25:
                        report = log(f"B{k} {j + 1}/{len(blocks)}", t0, False)
            upstream = prev
            if k > 0:
                del state
            if k == 0:
                del sij
                sij = None
            if k == -1:
                dsij = None
            log(f"B{k}", t0)
        if perm is not None:
            restored = np.empty((len(vec), 3), dtype=np.float64)
            restored[perm] = dr.numpy()
            return energy.numpy(), restored
        return energy.numpy(), dr.numpy()
