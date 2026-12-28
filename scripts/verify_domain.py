"""Check sampled initial Si site energies and forces against native AlphaNet.

python scripts/verify_domain.py --input host.json --output verify.json
python scripts/verify_domain.py --repeat 108 --ids 1 10077696 --output refs.json

Only the initial geometry can be reconstructed from the RNG seed.  Use one
visible GPU or --cpu for a slower, host-only independent evaluation.  Weights, radial features, MLPs, messages and their derivatives
are evaluated by the original PyTorch modules without the optimized backend.
"""

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch
from ase.build import bulk
from benchmark_ops import check_report, make_model
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.checkpoint import checkpoint

from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


def positions(repeat, a):
    """Si atoms in one-based creation ID order, before LAMMPS sorts them."""
    basis = bulk("Si", "diamond", a, cubic=True).positions
    rng = np.random.RandomState(4)
    x = np.empty((8 * repeat**3, 3), dtype=np.float64)
    for start in range(0, len(x), 65536):
        out = x[start : start + 65536]
        idx = np.arange(start, start + len(out))
        # ASE repeats the z cell fastest, then y, then x.
        out[:] = np.stack(np.unravel_index(idx // 8, (repeat,) * 3), axis=1)
        out *= a
        out += basis[idx % 8]
        out += rng.normal(0.0, 0.02, out.shape)
        np.remainder(out, repeat * a, out=out)
    return x


def minimum_image(dr, box):
    return dr - box * np.rint(dr / box)


def domain(x, center, box, cutoff, hops, return_order=False):
    """Periodic cutoff graph ordered by increasing hop count from center."""
    if np.any(np.asarray(box) <= 2 * cutoff):
        raise ValueError("The reference requires a box wider than twice the cutoff")
    # A path with at most 2*hops edges cannot leave this metric ball.
    keep = []
    for start in range(0, len(x), 131072):
        dr = minimum_image(x[start : start + 131072] - x[center], box)
        keep.append(
            start + np.flatnonzero(np.einsum("ij,ij->i", dr, dr) <= (2 * hops * cutoff + 1.0e-8) ** 2)
        )
    ids = np.concatenate(keep)
    p = x[ids]
    u, v = cKDTree(p, boxsize=box).query_pairs(cutoff + 1.0e-9, output_type="ndarray").T
    dr = minimum_image(p[v] - p[u], box)
    ok = np.einsum("ij,ij->i", dr, dr) < cutoff**2
    u, v = u[ok], v[ok]
    i, j = np.r_[u, v], np.r_[v, u]
    adj = csr_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(len(p),) * 2)
    depth = np.full(len(p), 2 * hops + 1, dtype=np.int32)
    depth[np.searchsorted(ids, center)] = 0
    for h in range(1, 2 * hops + 1):
        depth[(depth > h) & (adj @ (depth == h - 1))] = h

    # Only the outermost SENDERS are needed, and only for NeighborEmb.
    order = np.argsort(depth, kind="stable")
    counts = np.searchsorted(depth[order], np.arange(2 * hops + 1), side="right")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    good = depth[i] < 2 * hops
    i, j = inv[i[good]], inv[j[good]]
    order_e = np.lexsort((j, i))
    i, j = i[order_e], j[order_e]
    p = p[order[: counts[-1]]]
    if not len(i) or max(i.max(), j.max()) >= len(p):
        raise RuntimeError("Empty or incomplete local graph")
    graph = (p, np.stack((j, i)), minimum_image(p[j] - p[i], box), counts)
    if return_order:
        return graph, ids[order[: counts[-1]]]
    return graph


def recompute(op, *args):
    # Non-reentrant checkpointing supports the wrapper's autograd.grad.
    return checkpoint(op, *args, use_reentrant=False, preserve_rng_state=False)


class Project(nn.Module):
    """Limit the native scalarization MLP's [edges, 176, 44] activation."""

    def __init__(self, op, tile):
        super().__init__()
        self.op, self.tile = op, tile

    def forward(self, x):
        return torch.cat([recompute(self.op, b) for b in x.split(self.tile)], dim=0)


class Message(nn.Module):
    """Keep every incoming edge to each receiver still needed by the readout."""

    def __init__(self, op, end):
        super().__init__()
        self.op, self.end = op, end

    def forward(self, s, v, edge, radial, weight, direction, rope, mask):
        end = self.end
        return recompute(
            self.op,
            s,
            v,
            edge[:, :end],
            radial[:end],
            weight[:end],
            direction[:end],
            rope,
            None if mask is None else mask[:end],
        )


class Readout(nn.Module):
    """Only the inner sites contribute derivatives to the wrapper's sum."""

    def __init__(self, op, count):
        super().__init__()
        self.op, self.count = op, count

    def forward(self, x):
        y = self.op(x[: self.count])
        return torch.nn.functional.pad(y, (0, 0, 0, len(x) - self.count))


def native(w, graph, tile, species=None):
    p, edges, dr, counts = graph
    if tile:
        # The original wrapper differentiates a sum of all site energies.
        # For L message layers its dependency radius is L+2, since the
        # initial scalar and vector embeddings each add one hop. More remote
        # readouts only leave an additive species constant, with zero gradient.
        w = copy.deepcopy(w)
        layers = len(w.message_layers)
        hops = layers + 2
        w.lin = Project(w.lin, tile)
        for k in range(layers):
            radius = hops + layers - 1 - k
            end = int(np.searchsorted(edges[1], counts[radius]))
            w.message_layers[k] = Message(w.message_layers[k], end)
        w.last_layer = Readout(w.last_layer, int(counts[hops]))
        w.last_layer_quantum = Readout(w.last_layer_quantum, int(counts[hops]))
        w.eval()
    cfg = dict(device=w.a.device, dtype=w.a.dtype)
    if species is None:
        species = np.full(len(p), 14, np.int64)
    if np.shape(species) != (len(p),):
        raise ValueError("Misaligned species array")
    data = dict(
        positions=torch.as_tensor(p, **cfg),
        vectors=torch.as_tensor(dr, **cfg),
        edge_index=torch.as_tensor(edges, dtype=torch.long, device=w.a.device),
        node_attrs=torch.as_tensor(species, device=w.a.device, dtype=torch.long),
        natoms=(len(p), len(p)),
    )
    _, atom, grad = w(data)
    # dE/d(x_j - x_i) contributes with opposite signs to the two endpoints.
    j, i = data["edge_index"]
    force = grad[i == 0].double().sum(0) - grad[j == 0].double().sum(0)
    return float(atom[0].detach()), force.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=pathlib.Path, help="benchmark_domains.py JSON")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+", help="One-based atom IDs")
    parser.add_argument("--dtype", choices=("32", "64"), default="32")
    parser.add_argument("--cpu", action="store_true", help="Use host memory for the independent model")
    parser.add_argument("--tile", type=int, default=8192)
    parser.add_argument("--repeat", type=int, default=108, help="Without --input")
    parser.add_argument("--lattice", type=float, default=5.435, help="Without --input")
    a = parser.parse_args()
    check_report(parser, a.output, a.input)
    if a.tile < 1 or (not a.cpu and not torch.cuda.is_available()):
        parser.error("Use --cpu or one visible CUDA GPU, and a positive tile size")
    samples = {}
    width = None
    if a.input:
        from benchmark_ops import checkpoint_digest

        host = json.loads(a.input.read_text())
        if host.get("checkpoint_sha256") != checkpoint_digest():
            raise ValueError("Benchmark and current checkpoint differ")
        width = host.get("phase_width", 0.0)
        first = next(row for row in host["rows"] if row["step"] == 0)
        if host["seed"] != 4 or host["rattle_A"] != 0.02:
            parser.error("Expected Si rattle_A=0.02 and seed=4")
        a.repeat, a.lattice = host["repeat"], host["lattice"]
        if host["atoms"] != 8 * a.repeat**3:
            parser.error("Unexpected Si cell size")
        samples = {s["id"]: s for s in first["samples"]}
    ids = a.ids or list(samples)
    if not ids or any(
        tag < 1 or tag > 8 * a.repeat**3 or (a.input and tag not in samples) for tag in ids
    ):
        parser.error("Provide initial sample IDs in --input or specify --ids")
    device = "cpu" if a.cpu else "cuda"
    model, _ = make_model(dtype=a.dtype, fused=False, device=device, phase_width=width)
    w = AlphaNetEdgeForcesWrapper(model.model).eval().to(device).requires_grad_(False)
    if a.input and host.get("cinf", False) != w.cinf:
        raise ValueError("Benchmark and checkpoint disagree on cinf")
    hops = len(w.message_layers) + 2
    cutoff = float(w.cutoff)
    box = a.repeat * a.lattice
    # Check checkpointing and output masking against the unaltered wrapper.
    small = domain(positions(3, 5.435), 0, 3 * 5.435, cutoff, hops)
    e0, f0 = native(w, small, 0)
    e1, f1 = native(w, small, min(a.tile, 1024))
    control = dict(dSite=abs(e0 - e1), dF_max=float(abs(f0 - f1).max()))
    if not (control["dSite"] <= 1.0e-5 and control["dF_max"] <= 1.0e-4):
        raise RuntimeError(f"Small native control failed: {control}")
    del small
    if not a.cpu:
        torch.cuda.empty_cache()
    x = positions(a.repeat, a.lattice)
    rows = []
    result = dict(
        atoms=len(x),
        repeat=a.repeat,
        lattice=a.lattice,
        step=0,
        cinf=w.cinf,
        phase_width=w.phase_width,
        dtype=a.dtype,
        site_hops=hops,
        domain_hops=2 * hops,
        gpu=None if a.cpu else torch.cuda.get_device_name(),
        tile=a.tile,
        control_216=control,
        compared=bool(samples),
        rows=rows,
    )
    for tag in ids:
        start = time.perf_counter()
        if not a.cpu:
            torch.cuda.reset_peak_memory_stats()
        center = tag - 1
        if samples:
            sample = samples[tag]
            dx = minimum_image(x[center] - np.array(sample["x_A"]), box)
            if not np.max(abs(dx)) <= 1.0e-8:
                raise ValueError(f"Creation ID {tag} does not match step 0 coordinates: {dx}")
        graph = domain(x, center, box, cutoff, hops)
        e, f = native(w, graph, a.tile)
        row = dict(
            id=tag,
            x_A=x[center].tolist(),
            site_eV=e,
            f_eV_A=f.tolist(),
            counts_by_hop=graph[-1].tolist(),
            edges=graph[1].shape[1],
            elapsed_s=time.perf_counter() - start,
            allocated_GiB=0.0 if a.cpu else torch.cuda.max_memory_allocated() / 2**30,
            reserved_GiB=0.0 if a.cpu else torch.cuda.max_memory_reserved() / 2**30,
        )
        if samples:
            df = np.asarray(sample["f_eV_A"]) - f
            row.update(
                dSite=abs(sample["site_eV"] - e), dF_eV_A=df.tolist(), dF_max=float(abs(df).max())
            )
        del graph
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if a.cpu:
        import resource

        result["host_peak_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        result["device"] = device
    if samples:
        result["dSite_max"] = max(r["dSite"] for r in rows)
        result["dF_max"] = max(r["dF_max"] for r in rows)
        result["passed"] = result["dSite_max"] <= 1.0e-4 and result["dF_max"] <= 1.0e-4
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if samples and not result["passed"]:
        raise RuntimeError("Sample error exceeded 1e-4 eV or 1e-4 eV/Angstrom")


if __name__ == "__main__":
    main()
