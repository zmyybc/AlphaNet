"""Periodic Voronoi partitions and optional exact-shape domain graph replay."""

import time

import numpy as np
import torch


def partition(x, box, block, lattice="cube", shift=0.0, limit=1.16, grid=None):
    """Return disjoint owners ordered by their closest periodic bin center.

    Only the choice of owner is shifted. Coordinates, distances, interaction
    cutoffs and dependency cones are independent of the lattice and shift.
    """
    n = len(x)
    basis = {"cube": 1, "bcc": 2, "fcc": 4}
    if lattice not in basis or not 1.0 <= limit <= 3.0:
        raise ValueError("Use cube/bcc/fcc and a block limit from 1 to 3")
    if block >= n:
        return None, [(0, n)]
    sides = np.asarray(box, dtype=np.float64)
    width = (np.prod(sides) * block * basis[lattice] / n) ** (1 / 3)
    dims = np.maximum(1, np.rint(sides / width).astype(np.int64))
    if grid is not None:
        dims = np.asarray(grid)
        if (
            dims.shape != (3,)
            or dims.dtype.kind not in "iu"
            or np.min(dims) < 1
            or np.max(dims) > 100000
        ):
            raise ValueError("Expected three positive integer cell counts")
        dims = dims.astype(np.int64)
    if int(np.prod(dims)) * basis[lattice] > max(100000000, 64 * n):
        raise ValueError("Spatial partition too sparse")
    size = torch.as_tensor(sides / dims, device=x.device)
    origin = torch.as_tensor(shift, dtype=x.dtype, device=x.device)
    if origin.shape not in ((), (3,)):
        raise ValueError("Shift must be a scalar or three lengths in angstroms")
    u = (x + origin) / size

    def label(grid):
        a, b, c = grid.long().unbind(1)
        return ((a % int(dims[0])) * int(dims[1]) + b % int(dims[1])) * int(dims[2]) + c % int(dims[2])

    if lattice == "cube":
        key = label(u.floor())
    else:
        # Corner and body-center sublattices, or the four FCC sublattices.
        grid = u.round()
        best = ((u - grid) * size).square().sum(1)
        key = label(grid) * basis[lattice]
        offsets = (
            ((0.5, 0.5, 0.5),)
            if lattice == "bcc"
            else ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
        )
        for tag, offset in enumerate(offsets, 1):
            shifted = u - u.new_tensor(offset)
            candidate = shifted.round()
            d = ((shifted - candidate) * size).square().sum(1)
            key = torch.where(d < best, label(candidate) * basis[lattice] + tag, key)
            best = torch.minimum(best, d)
    order = torch.argsort(key, stable=True)
    _, used = torch.unique_consecutive(key[order], return_counts=True)
    count = used.cpu().tolist()
    bounds = []
    capacity = max(1, int(block * limit))
    a = 0
    for size in count:
        if size:
            pieces = (size + capacity - 1) // capacity
            bounds.extend((a + size * t // pieces, a + size * (t + 1) // pieces) for t in range(pieces))
        a += size
    return order, bounds


class DomainGraph:
    """Replay only identical shell sizes. No reuse of positions or topology."""

    def __init__(self):
        self.key = self.graph = None
        self.hits = self.misses = 0
        self.attempted = False
        self.capture_s = 0.0

    def run(self, evaluate, model, z, edges, r, nr, ne, settings):
        signature = id(model), tuple(nr), tuple(ne), settings, z.device, r.dtype
        if self.graph is None and not self.attempted:
            self.attempted = True
            self.key = signature
            if (hasattr(model, "_local10") and not hasattr(model, "_local21")) or any(
                hasattr(l.dir_proj, "_blas9") for l in model.message_layers
            ):
                raise ValueError("Graph replay needs a Triton projection and Triton or local21 packing")
            t0 = time.perf_counter()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            self.buffers = [v.detach().clone() for v in (z, edges, r)]
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    evaluate(model, *self.buffers, nr, ne, *settings)
            stream.synchronize()
            # Release unused warm-up allocations before reserving a graph pool.
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = evaluate(model, *self.buffers, nr, ne, *settings)
            self.capture_s = time.perf_counter() - t0
        if signature != self.key or self.graph is None:
            # Do not pin a second graph pool when the shell sizes vary.
            self.graph = self.outputs = self.buffers = None
            self.misses += 1
            return evaluate(model, z, edges, r, nr, ne, *settings)
        for buf, src in zip(self.buffers, (z, edges, r)):
            buf.copy_(src)
        self.graph.replay()
        self.hits += 1
        # Consumed before the next graph replay on the same CUDA stream.
        return self.outputs
