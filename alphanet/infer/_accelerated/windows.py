"""Limit resident graph size by staging spatial windows from host memory.

The outer windows only select atoms. They do not introduce artificial
periodic boundaries. Each CUDA graph uses the original orthorhombic box
and globally unique source coordinates. All contributions to halo forces
are accumulated in FP64 on the host, while sites have exactly one owner.
"""

import itertools
import math
import resource
import time

import numpy as np


def _three(v, name):
    a = np.asarray(v)
    if a.shape == ():
        a = np.repeat(a, 3)
    if a.shape != (3,) or a.dtype.kind not in "iu" or a.min() < 1 or a.max() > 100000:
        raise ValueError("Use one or three small positive integers for " + name)
    return a.astype(np.int64)


class Windows:
    def __init__(self, x, box, block, partition, window, radius, row_radius=None):
        lattice, shift, limit, grid = partition
        basis = {"cube": 1, "bcc": 2, "fcc": 4}
        n = len(x)
        box = np.asarray(box, np.float64)
        if (
            n <= 0
            or block < 1
            or lattice not in basis
            or not 1.0 <= limit <= 3.0
            or box.shape != (3,)
            or not np.isfinite(box).all()
            or box.min() <= 0
            or not 0.0 < radius < math.inf
        ):
            raise ValueError("Invalid window partition")
        nb = basis[lattice]
        width = (float(np.prod(box)) * block * nb / n) ** (1.0 / 3.0)
        dims = (
            np.maximum(1, np.rint(box / width).astype(np.int64))
            if grid is None
            else _three(grid, "grid")
        )
        if math.prod(int(d) for d in dims) * nb > max(10000000, 4 * n):
            raise ValueError("Excessively sparse outer window partition")
        self.trim = False
        if isinstance(window, dict):
            if (
                set(window) - {"shape", "trim"}
                or "shape" not in window
                or type(window.get("trim", True)) is not bool
            ):
                raise ValueError("Window expects shape and optionally trim")
            self.trim = window.get("trim", True)
            window = window["shape"]
        if self.trim:
            if row_radius is None or not 0.0 < row_radius < radius:
                raise ValueError("The active-row radius must be smaller than the sender radius")
            self.radii = radius, row_radius
            self.xyz = np.asarray(x)
        step = _three(window, "window")
        cell = box / dims
        origin = np.asarray(shift, dtype=np.float64)
        if origin.shape not in ((), (3,)) or not np.isfinite(origin).all():
            raise ValueError("Use a finite scalar or three lengths for shift")
        # In cell units a cube owner lies in [key,key+1]. A BCC or FCC
        # owner lies in [key-.5,key+1] on each axis. A site outside the
        # padded range has minimum separation >= (pad-slack)*cell in
        # some direction, including across the periodic seam.
        slack = 0.0 if lattice == "cube" else 0.5
        pad = np.floor((radius + 1.0e-7) / cell + slack).astype(np.int64) + 1
        offsets = (
            ()
            if nb == 1
            else (
                ((0.5, 0.5, 0.5),) if nb == 2 else ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
            )
        )
        keys = np.empty(n, np.int64)

        def labels(v):
            i, j, k = (v.astype(np.int64) % dims).T
            return ((i * dims[1] + j) * dims[2] + k) * nb

        for k in range(0, n, 131072):
            part = slice(k, k + 131072)
            pos = (np.asarray(x[part], np.float64) + origin) / cell
            if not np.isfinite(pos).all() or abs(pos).max(initial=0) > 2**36:
                raise ValueError("Invalid coordinates for spatial windows")
            # Reduce before rounding so that large periodic images have
            # the same bounded coordinate range as wrapped inputs.
            pos %= dims
            corner = np.rint(pos) if offsets else np.floor(pos)
            key = labels(corner)
            if offsets:
                best = np.square((pos - corner) * cell).sum(1)
                for tag, offset in enumerate(offsets, 1):
                    v = pos - offset
                    idx = np.rint(v)
                    d = np.square((v - idx) * cell).sum(1)
                    key = np.where(d < best, labels(idx) + tag, key)
                    best = np.minimum(best, d)
            keys[part] = key
        self.geometry = box, cell, origin, slack
        self.order = np.argsort(keys, kind="stable")
        self.ptr = np.r_[
            0, np.cumsum(np.bincount(keys, minlength=int(dims.prod()) * nb), dtype=np.int64)
        ]
        self.dims, self.pad, self.step, self.nb = dims, pad, step, nb
        self.capacity = max(1, int(block * limit))
        self.count = int(np.prod((dims + step - 1) // step))

    def __iter__(self):
        for ids, bounds, active in self.iterate():
            yield ids, bounds

    def iterate(self):
        dims = self.dims

        def numbers(start, stop, pad):
            axes = []
            for a, b, p, d in zip(start, stop, pad, dims):
                # Use every cell at most once, even for small periodic boxes.
                lo = a - p
                axes.append(np.arange(lo, min(b + p, lo + d), dtype=np.int64) % d)
            i, j, k = np.ix_(*axes)
            grid = ((i * dims[1] + j) * dims[2] + k).ravel()
            return (grid[:, None] * self.nb + np.arange(self.nb)).ravel()

        for start in itertools.product(*(range(0, int(d), int(s)) for d, s in zip(dims, self.step))):
            start = np.asarray(start, dtype=np.int64)
            stop = np.minimum(dims, start + self.step)
            core = numbers(start, stop, (0, 0, 0))
            extended = numbers(start, stop, self.pad)
            halo = np.setdiff1d(extended, core, assume_unique=True)
            parts, bounds = [], []
            a = 0
            for key in core:
                lo, hi = self.ptr[key : key + 2]
                length = int(hi - lo)
                if not length:
                    continue
                parts.append(self.order[lo:hi])
                n = (length + self.capacity - 1) // self.capacity
                bounds.extend((a + length * j // n, a + length * (j + 1) // n) for j in range(n))
                a += length
            if not a:
                continue
            for key in halo:
                lo, hi = self.ptr[key : key + 2]
                if hi > lo:
                    parts.append(self.order[lo:hi])
            ids = np.concatenate(parts)
            active = len(ids)
            if self.trim:
                from alphanet.infer._accelerated.window_pruning import prune

                box, cell, origin, slack = self.geometry
                center = 0.5 * (start + stop - slack) * cell - origin
                ids, active = prune(self.xyz, box, center, ids, a, *self.radii)
            yield ids, bounds, active


def run(engine, m, z, x, box):
    import torch

    start = time.perf_counter()
    # With four messages the S embedding and the neighbor embedding add
    # another two directed edges to the longest site-dependency path.
    depth = len(m.message_layers)
    windows = Windows(
        x,
        box,
        engine.block,
        engine.partition,
        engine.window,
        (depth + 2) * float(m.cutoff),
        (depth + 1) * float(m.cutoff),
    )
    n = len(x)
    site = np.empty(n, dtype=np.float64)
    force = np.zeros((n, 3), dtype=np.float64)
    virial = np.zeros((3, 3), dtype=np.float64)
    ordered = time.perf_counter() - start
    done = intervals = total_edges = peak_candidates = candidates = 0
    radius_halos = messages = 0.0
    active_total = peak_active = 0
    totals = dict(graph_s=0.0, build_s=0.0, eval_s=0.0, tally_s=0.0)
    if engine.vram_GiB is not None:
        totals.update(budget_oom=0, budget_splits=0, budget_fallback=0, retry_s=0.0, budget_domains=0)
    if hasattr(m, "_guard30"):
        if engine._limits30["method"] == "branch":
            totals.update(phase_queries=0, phase_batches=0, phase_corrections=0)
        else:
            totals.update(refined_sites=0, replay_groups=0, refine_s=0.0)
    marker = time.perf_counter()
    verbose = engine.verbose
    try:
        engine.verbose = False
        for t, (ids, groups, active) in enumerate(windows.iterate(), 1):
            count = groups[-1][1]
            e, f, v = engine._evaluate_ordered(m, z[ids], x[ids], box, groups, active)
            active_total += active
            peak_active = max(peak_active, active)
            ns, nt, edges = engine.dimensions
            if ns != count or nt != len(ids) or e.shape != (ns,) or f.shape != (nt, 3):
                raise RuntimeError("Inconsistent staging dimensions")
            site[ids[:count]] = e
            force[ids] += f
            virial += v
            done += count
            total_edges += edges
            intervals += len(groups)
            candidates += nt
            peak_candidates = max(peak_candidates, nt)
            stage = engine.profile[-1]
            radius_halos += engine.halo_ratio * count
            messages += stage["message_ratio"] * depth * edges
            for k in totals:
                totals[k] += stage[k]
            if verbose and (t == 1 or time.perf_counter() - marker > 35.0):
                marker = time.perf_counter()
                print("WINDOW", t, done, n, nt, round(marker - start, 3), flush=True)
    finally:
        engine.verbose = verbose
    if done != n:
        raise RuntimeError("Incomplete window partition")
    engine.dimensions = [n, n, int(total_edges)]
    engine.halo_ratio = radius_halos / n
    entry = dict(
        stage="windows",
        count=t,
        domains=intervals,
        grid=windows.dims.tolist(),
        window=windows.step.tolist(),
        pad=windows.pad.tolist(),
        peak_candidates=peak_candidates,
        staging_factor=candidates / n,
        order_s=ordered,
        halo_ratio=engine.halo_ratio,
        message_ratio=messages / max(1, depth * total_edges),
        sec=time.perf_counter() - start,
        gpu_GiB=torch.cuda.max_memory_allocated() / 2**30,
        rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        **totals,
    )
    if windows.trim:
        entry.update(
            peak_active=peak_active,
            active_factor=active_total / n,
            row_radius_A=windows.radii[1],
            sender_radius_A=windows.radii[0],
        )
    if engine.vram_GiB is not None:
        entry["vram_GiB"] = engine.vram_GiB
    if engine.graph is not None:
        entry.update(
            graph_hits=engine.graph.hits,
            graph_misses=engine.graph.misses,
            capture_s=engine.graph.capture_s,
        )
        if hasattr(engine.graph, "overflows"):
            entry.update(
                graph_captures=engine.graph.captures,
                graph_overflows=engine.graph.overflows,
                padded_work_factor=engine.graph.overhead,
            )
    engine.profile = [entry]
    if verbose:
        print("STAGE", entry, flush=True)
    return site, force, virial
