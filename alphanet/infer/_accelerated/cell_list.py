"""CUDA full neighbor CSR for a single orthorhombic periodic cell.

Inputs and all large allocations belong to PyTorch. CuPy launches raw kernels
on the caller's current torch stream through non-owning DLPack views. Only
scalar checks and the allocation length cross to the host. The list order
within each row depends on the cell histogram's atomic insertion order.
"""

import math
from functools import lru_cache

import numpy as np
import torch

# Multiples of 32. Benchmark 128 and 256 on a new GPU. Each warp visits a
# complete receiver, combining the neighboring x cells into contiguous runs.
_THREADS = 128
_MAX_CELLS = 1 << 24
_INT_MAX = (1 << 31) - 1


_SOURCE = r"""
// Two double4-sized tables live briefly during cell sorting. The fourth
// double's storage holds two int32 fields. No records are allocated per pair.
struct __align__(16) Site {
    double x, y, z;
    int id, cell;
};
static_assert(sizeof(Site) == 32, "Invalid site layout");

__device__ __forceinline__ int bin(double x, double length, int cells) {
    // Use the periodic origin at zero, independently of the simulation origin.
    double u = x;
    if (u < 0.0 || u >= length) {
        u = fmod(u, length);
        if (u < 0.0) u += length;
    }
    int k = __double2int_rd(u * (double(cells) / length));
    return min(cells - 1, max(k, 0));
}

extern "C" __global__ void histogram(
    const double *x, int n, double lx, double ly, double lz, int nx, int ny, int nz,
    Site *staged, int *count, int *error)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long p = 3LL * i;
    Site a;
    a.x = x[p]; a.y = x[p+1]; a.z = x[p+2];
    if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z)) {
        atomicOr(error, 1);
        return;
    }
    a.cell = bin(a.x, lx, nx) + nx * (bin(a.y, ly, ny) + ny * bin(a.z, lz, nz));
    a.id = atomicAdd(count + a.cell, 1);
    staged[i] = a;
}

extern "C" __global__ void place(
    const Site *staged, const int *cell_ptr, int n, Site *sorted)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Site a = staged[i];
    const int dest = cell_ptr[a.cell] + a.id;
    a.id = i;
    sorted[dest] = a;
}

__device__ __forceinline__ int shift_bin(int i, int n) {
    return i < 0 ? i + n : (i >= n ? i - n : i);
}

__device__ __noinline__ double far_delta(double a, double b, double length) {
    // Unwrapped coordinates can span arbitrarily many periods. Reducing
    // separately also handles overflow in the original difference.
    double x = fmod(a, length), y = fmod(b, length);
    if (x < 0.0) x += length;
    if (y < 0.0) y += length;
    return fabs(x - y);
}

__device__ __forceinline__ double distance_axis(double a, double b, double length) {
    // Preserve the original difference for pairs already in the same box.
    double d = fabs(a - b);
    if (d > length) d = far_delta(a, b, length);
    return fmin(d, length - d);
}

extern "C" __global__ void neighbors(
    const Site *sorted, const int *cell_ptr, int n,
    double lx, double ly, double lz, int nx, int ny, int nz, double cut2,
    int active, int write, int *row, int *sender, int *error)
{
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= n) return;
    const Site a = sorted[t];
    // Each warp handles a sorted receiver. Original indices identify the
    // suffix of pure senders in the outermost dependency shell.
    if (a.id >= active) {
        if (!write && lane == 0) row[a.id] = 0;
        return;
    }
    const int plane = nx * ny;
    const int iz = a.cell / plane;
    const int rem = a.cell - iz * plane;
    const int iy = rem / nx;
    const int ix = rem - iy * nx;
    const int begin = write ? row[a.id] : 0;
    const int capacity = write ? row[a.id+1] - begin : 0;
    int degree = 0;

    // With two cells the -1 and +1 neighbors coincide. Visit exactly two
    // choices along that axis. A three-cell x axis is one complete run too.
    const int x0 = nx <= 3 ? 0 : max(0, ix - 1);
    const int x1 = nx <= 3 ? nx : min(nx, ix + 2);
    const bool seam = nx > 3 && (ix == 0 || ix == nx - 1);
    const int other = ix == 0 ? nx - 1 : 0;
    const unsigned prior = (1u << lane) - 1u;
    for (int dz = -1; dz <= (nz == 2 ? 0 : 1); ++dz) {
        const int z = shift_bin(iz + dz, nz);
        for (int dy = -1; dy <= (ny == 2 ? 0 : 1); ++dy) {
            const int y = shift_bin(iy + dy, ny);
            const int base = z * plane + y * nx;
            for (int part = 0; part <= int(seam); ++part) {
                const int lo = cell_ptr[base + (part ? other : x0)];
                const int hi = cell_ptr[base + (part ? other + 1 : x1)];
                for (int p = lo; p < hi; p += 32) {
                    int id = -1;
                    bool hit = false;
                    if (lane < hi - p) {
                        const Site b = sorted[p + lane];
                        id = b.id;
                        const double dx = distance_axis(a.x, b.x, lx);
                        const double dy0 = distance_axis(a.y, b.y, ly);
                        const double dz0 = distance_axis(a.z, b.z, lz);
                        const double rr = (dx * dx + dy0 * dy0) + dz0 * dz0;
                        hit = (id != a.id && rr < cut2);
                        if (hit && rr == 0.) atomicOr(error, 4);
                    }
                    const unsigned accepted = __ballot_sync(0xffffffffu, hit);
                    if (write && hit) {
                        const int slot = degree + __popc(accepted & prior);
                        if (slot < capacity) sender[begin + slot] = id;
                    }
                    degree += __popc(accepted);
                }
            }
        }
    }
    if (lane == 0) {
        if (!write) row[a.id] = degree;
        else if (degree != capacity) atomicOr(error, 2);
    }
}
"""


def _grid_shape(lengths, cutoff, n):
    # Bound the histogram for a sparse box. Coarsening retains the full
    # neighbor stencil. A small margin protects bin assignment at roundoff.
    limit = max(8, min(_MAX_CELLS, 2 * n))
    scale = 1.0 - 16.0 * np.finfo(np.float64).eps
    bins = [max(2, int(min(limit // 4, (float(length) * scale) / cutoff))) for length in lengths]
    while math.prod(bins) > limit:
        k = max(range(3), key=bins.__getitem__)
        bins[k] = max(2, (bins[k] + 1) // 2)
    return tuple(bins)


@lru_cache(maxsize=None)
def _kernels(device_index):
    # RawModule binds to the selected device. Use identical FP64 arithmetic
    # in counting and filling, with no fast math or fused contraction.
    import cupy as cp

    module = cp.RawModule(code=_SOURCE, options=("--std=c++11", "--fmad=false"))
    return tuple(module.get_function(name) for name in ("histogram", "place", "neighbors"))


@torch.no_grad()
def build_graph(x, box, cutoff, check_overlap=False, receivers=None):
    """Return torch.int32 CUDA (ptr, j) for all ordered pairs with r < cutoff.

    x is a CUDA float64 (N,3) tensor. box contains the three periodic side
    lengths, each strictly larger than twice cutoff. Self indices are excluded.
    Coordinates may be wrapped or unwrapped. Edges use original atom indices.
    With receivers < N, suffix sites can only send and have empty CSR rows.
    """
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.float64
        or x.ndim != 2
        or x.size(1) != 3
    ):
        raise ValueError("Expected a CUDA float64 tensor of shape (N,3)")
    lengths = np.asarray(box, dtype=np.float64)
    cutoff = float(cutoff)
    cut2 = cutoff * cutoff
    if not (cutoff > 0 and math.isfinite(cut2) and cut2 > 0):
        raise ValueError("Require a finite positive cutoff and representable cutoff squared")
    if lengths.shape != (3,) or not np.isfinite(lengths).all() or not (lengths > 2.0 * cutoff).all():
        raise ValueError("Require three finite orthorhombic lengths > 2*cutoff")
    n = x.size(0)
    if receivers is None:
        receivers = n
    if type(receivers) is not int or not 0 <= receivers <= n:
        raise ValueError("Invalid receiver prefix")
    if n > _INT_MAX - 32:
        raise OverflowError("Atom count exceeds the int32 neighbor traversal limit")
    device = x.device
    if not n:
        return (
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )

    import cupy as cp

    bins = _grid_shape(lengths, cutoff, n)
    cells = math.prod(bins)
    grid = ((n + _THREADS - 1) // _THREADS,)
    warps = _THREADS // 32
    row_grid = ((n + warps - 1) // warps,)
    shape = (*map(np.float64, lengths), *map(np.int32, bins))
    atom_count = np.int32(n)
    current = torch.cuda.current_stream(device)
    with (
        torch.cuda.device(device),
        cp.cuda.Device(device.index),
        cp.cuda.ExternalStream(current.cuda_stream),
    ):
        histogram, place, neighbors = _kernels(device.index)
        coords = x.detach().contiguous()
        staged = torch.empty((n, 4), device=device, dtype=torch.float64)
        count = torch.zeros(cells, device=device, dtype=torch.int32)
        error = torch.zeros(1, device=device, dtype=torch.int32)
        view = cp.from_dlpack
        flag = view(error)
        histogram(
            grid, (_THREADS,), (view(coords), atom_count, *shape, view(staged), view(count), flag)
        )
        if error.item():
            raise ValueError("Non-finite atomic coordinate")
        del coords
        cell_ptr = torch.empty(cells + 1, device=device, dtype=torch.int32)
        cell_ptr[0].zero_()
        torch.cumsum(count, 0, dtype=torch.int32, out=cell_ptr[1:])
        del count
        table = torch.empty_like(staged)
        records, offsets = view(table), view(cell_ptr)
        place(grid, (_THREADS,), (view(staged), offsets, atom_count, records))
        del staged

        # Freeze the sorted table for both passes. No atomic updates to it
        # occur during traversal. All edge offsets are checked before narrowing.
        degree = torch.empty(n, device=device, dtype=torch.int32)
        common = (records, offsets, atom_count, *shape, np.float64(cut2), np.int32(receivers))
        neighbors(row_grid, (_THREADS,), (*common, np.int32(0), view(degree), flag, flag))
        ends = torch.cumsum(degree, 0, dtype=torch.int64)
        del degree
        num_edges = int(ends[-1].item())
        if num_edges > _INT_MAX:
            raise OverflowError(f"{num_edges} directed edges exceed int32 CSR capacity")
        ptr = torch.empty(n + 1, device=device, dtype=torch.int32)
        ptr[0].zero_()
        ptr[1:].copy_(ends)
        del ends
        j = torch.empty(num_edges, device=device, dtype=torch.int32)
        if num_edges:
            neighbors(row_grid, (_THREADS,), (*common, np.int32(1), view(ptr), view(j), flag))
            problems = error.item()
            if problems & 2:
                raise RuntimeError("Neighbor count and fill disagree")
            if check_overlap and problems & 4:
                raise ValueError("Distinct atoms with identical periodic positions")
    return ptr, j
