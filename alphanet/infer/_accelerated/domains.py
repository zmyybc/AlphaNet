"""One GPU domain decomposition with resident directed CSR and FP64 tallies.

Each core site contributes exactly once. The gradient of each domain energy
acts on all its outgoing and incoming bonds. Displacements are evaluated
in FP64 with unique minimum images before rounding to AlphaNet FP32.
"""

import resource
import time

import numpy as np
import torch
import triton
import triton.language as tl

from alphanet.infer._accelerated.cell_list import build_graph
from alphanet.infer._accelerated.site_energy import _evaluate


@triton.jit
def _expand(PTR, J, FRONT, LUT, END, NEXT, COUNT, ES, ET, BASE, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = tl.load(FRONT + row)
    off = tl.load(PTR + i)
    size = tl.load(PTR + i + 1) - off
    begin = tl.load(END + row) - size
    for k in range(0, tl.cdiv(size, WIDTH)):
        u = k * WIDTH + tl.arange(0, WIDTH)
        ok = u < size
        # Inactive lanes target an already visited row.
        s = tl.load(J + off + u, ok, i)
        tl.store(ES + begin + u, s, ok)
        tl.store(ET + begin + u, BASE + row, ok)
        old = tl.atomic_cas(
            LUT + s, tl.full((WIDTH,), -1, tl.int32), tl.full((WIDTH,), -2, tl.int32), sem="relaxed"
        )
        new = (old == -1) & ok
        index = tl.atomic_add(COUNT + tl.full((WIDTH,), 0, tl.int32), 1, new, sem="relaxed")
        tl.store(NEXT + index, s, new)


def _domain(a, b, ptr, j, lut, depth, roots=None):
    device = ptr.device
    if roots is None:
        front = torch.arange(a, b, dtype=torch.int32, device=device)
        lut[a:b] = torch.arange(b - a, dtype=torch.int32, device=device)
    else:
        if roots.dtype != torch.int32 or len(roots) != b - a:
            raise ValueError("Expected a list of distinct local int32 roots")
        front = roots
        lut[front] = torch.arange(len(front), dtype=torch.int32, device=device)
    groups, src, dst = [front], [], []
    nr, ne = [b - a], [0]
    for _ in range(depth + 2):
        if len(front):
            counts = ptr[front + 1] - ptr[front]
            end = counts.cumsum(0, dtype=torch.int32)
            m = int(end[-1])
            send = j.new_empty(m)
            recv = j.new_empty(m)
            nout = j.new_zeros(1)
            nxt = j.new_empty(min(m, len(lut) - nr[-1]))
            if m:
                _expand[(len(front),)](
                    ptr, j, front, lut, end, nxt, nout, send, recv, nr[-1] - len(front), 32, num_warps=1
                )
            count = int(nout[0])
            front = nxt[:count].sort().values
            lut[front] = torch.arange(nr[-1], nr[-1] + count, device=device, dtype=torch.int32)
            groups.append(front)
            src.append(send)
            dst.append(recv)
        else:
            m = count = 0
        nr.append(nr[-1] + count)
        ne.append(ne[-1] + m)
    rows = torch.cat(groups)
    sender = torch.cat(src)
    target = torch.cat(dst)
    edges = torch.stack((lut[sender], target))
    lut[rows] = -1
    return rows, edges.long(), sender.long(), rows[target].long(), nr, ne


def _domains(x, box, block, reorder):
    """Align blocks to spatial bins. Avoid slicing off a tiny excess cell tail."""
    n = len(x)
    if not reorder or n <= block:
        return None, [(a, min(a + block, n)) for a in range(0, n, block)]
    width = (float(np.prod(box)) * block / n) ** (1 / 3)
    dims = np.maximum(1, np.rint(box / width).astype(np.int64))
    frac = x / torch.as_tensor(box, device=x.device)
    grid = ((frac - frac.floor()) * torch.as_tensor(dims, device=x.device)).long()
    key = (grid[:, 0] * int(dims[1]) + grid[:, 1]) * int(dims[2]) + grid[:, 2]
    order = torch.argsort(key, stable=True)
    _, used = torch.unique_consecutive(key[order], return_counts=True)
    sizes = used.cpu().numpy()
    bounds = []
    limit = max(1, int(block * 1.16))
    a = 0
    for volume in sizes.tolist():
        if volume:
            pieces = (volume + limit - 1) // limit
            for t in range(pieces):
                bounds.append((a + volume * t // pieces, a + volume * (t + 1) // pieces))
        a += volume
    return order, bounds


class DeviceEngine:
    def __init__(
        self,
        block=8192,
        verbose=False,
        tile=0,
        shrink=True,
        cache="stream",
        direct_layers=2,
        reorder=True,
        inner=0,
        lattice="cube",
        shift=0.0,
        limit=1.16,
        replay=False,
        grid=None,
        vram_GiB=None,
        window=None,
        refine=None,
    ):
        if block < 1 or tile < 0 or cache not in ("stream", "direct", "mixed", "weights"):
            raise ValueError("Invalid domain or tile settings")
        self.block, self.verbose, self.reorder = block, verbose, reorder
        self.settings = tile, shrink, cache, direct_layers
        if inner < 0 or inner and (tile or not shrink or cache != "stream"):
            raise ValueError("Use inner tiling with shrinking and without edge tiling")
        self.inner = inner
        self.partition = lattice, shift, limit, grid
        self.vram_GiB = vram_GiB
        self.window = window
        self.refine = refine
        if window is not None and not reorder:
            raise ValueError("Spatial windows require ordered domains")
        if vram_GiB is not None and replay:
            raise ValueError("Disable graph replay with an adaptive GPU memory target")
        self.graph = None
        if replay or isinstance(replay, dict):
            if inner:
                raise ValueError("Inner tiling is not capturable")
            if isinstance(replay, dict):
                if not shrink or tile or vram_GiB is not None:
                    raise ValueError("Variable-shape graph replay requires direct shrinking domains")
                from alphanet.infer._accelerated.padded_graph import PaddedGraph

                self.graph = PaddedGraph(**replay)
            else:
                from alphanet.infer._accelerated.partition import DomainGraph

                self.graph = DomainGraph()

    @torch.no_grad()
    def __call__(self, m, z, x, box):
        if not (
            m.a.is_cuda
            and m.a.dtype == torch.float32
            and not m.training
            and m.hidden_channels == 176
            and getattr(m, "_fast_mode", None) in ("phase", "fp3")
        ):
            raise ValueError("Use frozen CUDA AlphaNet with phase or fp3")
        if self.inner and not hasattr(m, "_radial_table"):
            raise ValueError("Inner tiling requires the AlphaNet LUT")
        if hasattr(m, "_guard30"):
            if self.inner or self.settings[0] or self.graph is not None or self.vram_GiB is not None:
                raise ValueError("Guarded replay requires direct fixed domains")
            from alphanet.infer._accelerated.refine import configure

            self._limits30 = configure(self.refine)
            if not hasattr(self, "_replay46"):
                self._replay46 = [] if self._limits30.get("edge_budget") else None
        elif self.refine is not None:
            raise ValueError("Select the guard30 mode before configuring refinement")
        n = len(z)
        box = np.asarray(box, np.float64)
        if n <= 0 or box.shape != (3,) or not np.isfinite(box).all() or min(box) <= 2 * float(m.cutoff):
            raise ValueError("Need nonempty periodic box with unique minimum images")
        if np.shape(x) != (n, 3) or np.shape(z) != (n,) or np.asarray(z).dtype.kind not in "iu":
            raise ValueError("Expected N coordinates and N integer atomic numbers")
        if not np.isfinite(x).all():
            raise ValueError("Positions must be finite")
        if z.min() < 1 or z.max() > 94:
            raise ValueError("Atomic numbers must be in the AlphaNet range 1 to 94")
        if self.window is not None:
            from alphanet.infer._accelerated.windows import run

            return run(self, m, np.asarray(z), np.asarray(x), box)
        return self._evaluate_ordered(m, z, x, box, None)

    @torch.no_grad()
    def _evaluate_ordered(self, m, z, x, box, groups, receivers=None):
        start = time.perf_counter()
        n, device = len(z), m.a.device
        xyz = torch.as_tensor(x, dtype=torch.float64, device=device).contiguous()
        types = torch.as_tensor(z, dtype=torch.long, device=device)
        size = torch.as_tensor(box, device=device)
        if groups is not None:
            order, domains = None, groups
        elif self.reorder and self.partition != ("cube", 0.0, 1.16, None):
            from alphanet.infer._accelerated.partition import partition

            order, domains = partition(xyz, box, self.block, *self.partition)
        else:
            order, domains = _domains(xyz, box, self.block, self.reorder)
        if order is not None:
            xyz, types = xyz[order], types[order]
        owners = domains[-1][1] if groups is not None else n
        if receivers is not None and not owners <= receivers <= n:
            raise ValueError("Every owner must have a receiver row")
        ptr, j = build_graph(xyz, box, float(m.cutoff), check_overlap=True, receivers=receivers)
        owner_edges = int(ptr[owners]) if groups is not None else len(j)
        self.dimensions = [owners, n, owner_edges]
        depth = len(m.message_layers)
        lut = j.new_full((n,), -1)
        site = xyz.new_empty(owners)
        flags = None
        phase_stats = None
        if hasattr(m, "_guard30") and self._limits30["method"] == "branch":
            from alphanet.infer._accelerated.branch_check import BranchCheck

            if any(getattr(op, "phase_width", 0.0) or op.smooth_angle for op in m.message_layers):
                raise ValueError("Branch refinement applies only to raw atan2 phases")

            phase_stats = dict(
                phase_queries=0,
                phase_batches=0,
                phase_corrections=torch.zeros((), device=device, dtype=torch.long),
            )
            phase_graph = xyz, types, size, ptr, j, lut
        elif hasattr(m, "_guard30"):
            from alphanet.infer._accelerated.refine import Observer, add

            flags = torch.zeros(owners, device=device, dtype=torch.bool)
        force = torch.zeros_like(xyz)
        virial = xyz.new_zeros((3, 3))
        torch.cuda.synchronize()
        graph_s = time.perf_counter() - start
        self.profile = []
        progress = time.perf_counter()
        total_halo = total_msg = top_nodes = top_edges = 0
        timings = []
        if self.vram_GiB is not None:
            from alphanet.infer._accelerated.memory_budget import run_domains

            run_domains(
                self,
                m,
                xyz,
                types,
                size,
                ptr,
                j,
                lut,
                site,
                force,
                virial,
                domains,
                start,
                graph_s,
                owner_edges,
            )
            domains = ()
        for t, (a, b) in enumerate(domains, 1):
            before, ready, done, end = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            before.record()
            rows, edges, src, dst, nr, ne = _domain(a, b, ptr, j, lut, depth)
            r = xyz[src] - xyz[dst]
            r -= torch.round(r / size) * size
            ready.record()
            if not ne[-1]:
                from alphanet.infer._accelerated.isolated import site_energy

                energy, grad = site_energy(m, types[a:b]), r.new_empty(0, 3)
            elif self.graph is not None:
                energy, grad = self.graph.run(
                    _evaluate, m, types[rows], edges, r, nr, ne, self.settings
                )
            elif self.inner:
                from alphanet.infer._accelerated.stripes import evaluate

                energy, grad = evaluate(m, types[rows], edges, r, nr, ne, self.inner)
            else:
                watcher = None
                if phase_stats is not None:
                    watcher = BranchCheck(m._guard30[0], rows, phase_graph, self._limits30, phase_stats)
                elif flags is not None:
                    watcher = Observer(
                        flags[a:b],
                        self._limits30["qfloor"],
                        self._limits30["angle"],
                        self._limits30.get("phase_layers"),
                    )
                energy, grad = _evaluate(
                    m,
                    types[rows],
                    edges,
                    r,
                    nr,
                    ne,
                    *self.settings,
                    observer=watcher,
                    sorted_receivers=True,
                )
            done.record()
            site[a:b].copy_(energy)
            deriv = grad.double()
            force.index_add_(0, dst, deriv)
            force.index_add_(0, src, deriv, alpha=-1.0)
            virial.addmm_(r.T, deriv, alpha=-1.0)
            end.record()
            total_halo += len(rows) - (b - a)
            total_msg += sum(ne[1 : depth + 1]) if self.settings[1] else ne[-1] * depth
            top_nodes = max(top_nodes, nr[-1])
            top_edges = max(top_edges, ne[-1])
            timings.append((before, ready, done, end))
            del rows, edges, src, dst, energy, grad, deriv, r
            if t == len(domains) or self.verbose and (t == 1 or time.perf_counter() - progress >= 35):
                end.synchronize()
                self.halo_ratio = total_halo / b
                parts = [
                    round(sum(q[k].elapsed_time(q[k + 1]) for q in timings) / 1000.0, 4)
                    for k in range(3)
                ]
                rec = dict(
                    stage=f"gpu {t}/{len(domains)}",
                    sec=round(time.perf_counter() - start, 4),
                    graph_s=round(graph_s, 4),
                    build_s=parts[0],
                    eval_s=parts[1],
                    tally_s=parts[2],
                    peak_nodes=top_nodes,
                    peak_edges=top_edges,
                    halo_ratio=self.halo_ratio,
                    message_ratio=total_msg / max(1, depth * owner_edges),
                    gpu_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    rss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
                )
                if self.graph is not None:
                    rec.update(
                        graph_hits=self.graph.hits,
                        graph_misses=self.graph.misses,
                        capture_s=self.graph.capture_s,
                    )
                    if hasattr(self.graph, "overflows"):
                        rec.update(
                            graph_captures=self.graph.captures,
                            graph_overflows=self.graph.overflows,
                            padded_work_factor=self.graph.overhead,
                        )
                if t == len(domains):
                    self.profile.append(rec)
                if self.verbose:
                    print("STAGE", rec, flush=True)
                progress = time.perf_counter()
        if phase_stats is not None:
            phase_stats["phase_corrections"] = int(phase_stats["phase_corrections"])
            self.profile[-1].update(phase_stats)
        if flags is not None:
            info = add(
                m,
                flags,
                xyz,
                types,
                size,
                ptr,
                j,
                lut,
                site,
                force,
                virial,
                self._limits30,
                self._replay46,
            )
            self.profile[-1].update(info)
            if not hasattr(self, "refine_totals"):
                self.refine_totals = dict(calls=0, active=0, sites=0, batches=0, seconds=0.0, edges=0)
            t = self.refine_totals
            t["calls"] += 1
            t["active"] += int(info["refined_sites"] > 0)
            t["sites"] += info["refined_sites"]
            t["batches"] += info["replay_groups"]
            t["seconds"] += info["refine_s"]
            t["edges"] += info.get("total_replay_edges", 0)
            self.profile[-1]["gpu_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        if order is not None:
            original = torch.empty_like(order)
            original[order] = torch.arange(n, device=device)
            site, force = site[original], force[original]
        return site.cpu().numpy(), force.cpu().numpy(), virial.cpu().numpy()
