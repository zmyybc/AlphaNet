"""Optional adaptive owner scheduling for GPU8 AlphaNet force evaluation.

vram_GiB is a soft target for this process's live PyTorch CUDA allocations,
including the model, global CSR and output buffers. It is not a limit on the
CUDA context, reserved allocator segments, external allocations or nvidia-smi.
Global sorting, graph construction, individual cone construction and final
output permutation must still fit. Avoid changing the process allocator or
resetting a caller's memory counters. Only CUDA allocator OOMs are retried.

The original direct/tiled configuration is preferred. For large overlapping
cones use layer stripes for LUT models and streamed edge tiles otherwise.
Stripes reuse the same weights and LUT, with standard embedding kernels and
FP32 saved activations even for direct +emb0 / +stash16 / +res16 modes.
Results can thus differ at floating point and activation packing precision.
"""

import gc
import math
import resource
import time

import torch

from alphanet.infer._accelerated.domains import _domain
from alphanet.infer._accelerated.site_energy import _evaluate

_K = 1024
_G = 1 << 30


def _room(device, target):
    live = torch.cuda.memory_allocated(device)
    free, _ = torch.cuda.mem_get_info(device)
    # This allocator's unused cache may be reusable but can be fragmented.
    cache = max(0, torch.cuda.memory_reserved(device) - live)
    return min(target - live, free + cache - (64 << 20)) - (24 << 20)


def _estimate(m, settings, nr, ne):
    """Conservative workspace estimates in bytes, specific to 176-wide AlphaNet.

    Direct evaluation retains the descriptor graph through shell D and two
    528-wide projections plus phase buffers per layer. Streamed evaluation
    retains node checkpoints, narrow geometry and one tile's edge workspace.
    Coefficients include FP64 geometry, tallies and transient gradients.
    """
    tile, shrink, cache, _ = settings
    n, e = nr[-1], ne[-1]
    if not e:
        return 96 * n + 64 * _K * min(n, 94)
    lut = hasattr(m, "_radial_table")
    if tile and cache == "stream":
        return _stream_base(n, e, lut) + min(tile, e) * 32 * _K
    d = len(ne) - 3
    descriptors = ne[d] if shrink else e
    messages = sum(ne[1 : d + 1]) if shrink else d * e
    per_edge = 768 if hasattr(m, "_emb16") else 1792
    if not lut or getattr(m, "cinf", False):
        per_edge += 3 * _K
    # Keep margin for partial packing and small inputs that skip packing.
    per_msg = 6 * _K
    if not tile and getattr(m, "_stash17", None) == 16 and ne[1] > 528:
        per_msg -= 1024
    return (
        n * 72 * _K + e * per_edge + descriptors * 14 * _K + messages * per_msg + min(tile, e) * 32 * _K
    )


def _stream_base(n, e, lut):
    return n * 76 * _K + e * (384 if lut else 640)


def _plan(engine, m, nr, ne, rows, ptr, room, previous, retry):
    """Return kind, stripe rows or edge tile, estimated bytes, split score."""
    n, e = nr[-1], ne[-1]
    if not e:
        cost = _estimate(m, engine.settings, nr, ne)
        return ("original" if cost <= room else "split", 0, cost, cost)
    tile = engine.settings[0]
    lut = hasattr(m, "_radial_table")
    cost = _estimate(m, engine.settings, nr, ne)
    # The auto launcher pins FAST (packed embeddings, local212, chain240).
    # On this path sampled direct allocations excluding the persistent CSR
    # were under 0.55 of the general FP32 estimate. Keep a margin plus
    # the reserve set by the launcher. This is a heuristic, not a bound.
    if getattr(engine, "_auto58", False) and e and not tile:
        cost = (cost * 60 + 99) // 100
    if not engine.inner and retry is None:
        if cost <= room:
            return "original", tile, cost, cost
        # A smaller owner set does not imply a smaller neighborhood. Stop
        # splitting early if the last bisection saved little, or owners are
        # already small. A split remains necessary if even replay cannot fit.
        if nr[0] > 512 and (not previous or cost < 0.8 * previous):
            return "split", 0, cost, cost
    if lut and not tile:
        # A stripe includes *all* edges of every recipient. A mean degree
        # would underestimate the most costly stripe near a dense inclusion.
        active = rows[: nr[-2]]
        degree = int((ptr[active + 1] - ptr[active]).max())
        base = n * 36 * _K + e * 192
        row = (64 + degree * 24) * _K
        cap = min(engine.inner or 16384, nr[-2], retry or nr[-2])
        count = min(cap, (room - base) // row)
        if count >= 1:
            return "stripe", count, base + row * count, cost
        return "split", 0, base + row, cost
    base = _stream_base(n, e, lut)
    cap = min(e, tile or 524288, retry or e)
    count = min(cap, (room - base) // (32 * _K))
    if count >= 1 and not any(hasattr(m, k) for k in ("_emb16", "_stash17", "_res18")):
        return "stream", count, base + count * 32 * _K, cost
    return "split", 0, base + 32 * _K, cost


def _compute(m, settings, kind, count, z, edges, r, nr, ne):
    if kind == "stripe":
        from alphanet.infer._accelerated.stripes import evaluate

        return evaluate(m, z, edges, r, nr, ne, count)
    if kind == "stream":
        settings = (count, True, "stream", 0)
    return _evaluate(m, z, edges, r, nr, ne, *settings)


def _attempt(engine, m, a, b, xyz, types, size, ptr, j, lut, room, previous, retry, info):
    # This stack frame owns all temporary graph and autograd references. Do
    # not expose them to the scheduler on either a split or a failed attempt.
    depth = len(m.message_layers)
    bound = 80 * (b - a) + 96 * int(ptr[b] - ptr[a])
    info["need"] = bound
    if bound > room:
        return None
    rows, edges, src, dst, nr, ne = _domain(a, b, ptr, j, lut, depth)
    kind, count, need, score = _plan(engine, m, nr, ne, rows, ptr, room, previous, retry)
    info.update(kind=kind, count=count, need=need, score=score)
    if kind == "split":
        return None
    r = xyz[src] - xyz[dst]
    r -= torch.round(r / size) * size
    z = types[rows]
    info["ready"] = time.perf_counter()
    energy, grad = _compute(m, engine.settings, kind, count, z, edges, r, nr, ne)
    deriv = grad.double()
    stress = -(r.T @ deriv)
    # No output has changed. Finish all speculative work before committing.
    torch.cuda.current_stream(xyz.device).synchronize()
    info.update(
        nodes=nr[-1],
        edges=ne[-1],
        messages=(
            ne[-1] * depth if kind == "original" and not engine.settings[1] else sum(ne[1 : depth + 1])
        ),
    )
    return energy, src, dst, deriv, stress


def _commit(a, b, result, site, force, virial):
    energy, src, dst, deriv, stress = result
    site[a:b].copy_(energy)
    force.index_add_(0, dst, deriv)
    force.index_add_(0, src, deriv, alpha=-1.0)
    virial.add_(stress)


def run_domains(
    engine,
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
    owner_edges=None,
):
    """Consume disjoint sorted GPU8 owner intervals. Called under no_grad."""
    # A staged window has a prefix of owners followed by halo senders.
    # Only the site energies are a prefix. Every row can contribute force.
    owners = len(site)
    if owner_edges is None:
        owner_edges = len(j) if owners == len(xyz) else int(ptr[owners])
    budget = engine.vram_GiB
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (float, int))
        or not math.isfinite(budget)
        or budget <= 0
        or engine.graph is not None
    ):
        raise ValueError("Use a positive finite vram_GiB without CUDA graph replay")
    if engine.settings[0] and any(hasattr(m, k) for k in ("_emb16", "_stash17", "_res18")):
        raise ValueError("Fused embeddings and packed activations require tile=0")
    device, target = xyz.device, int(budget * _G)
    depth = len(m.message_layers)
    peak_nodes = peak_edges = peak_cost = halo = messages = next_owner = 0
    splits = ooms = accepted = fallback = 0
    kinds = dict(original=0, stripe=0, stream=0)
    smallest = len(xyz)
    build_s = eval_s = tally_s = retry_s = 0.0
    progress = time.perf_counter()
    for left, right in domains:
        stack = [(left, right, None, None)]
        while stack:
            a, b, previous, retry = stack.pop()
            if a != next_owner or not a < b <= owners:
                raise ValueError("GPU8 expects disjoint contiguous sorted owner intervals")
            before = time.perf_counter()
            room = _room(device, target)
            if room <= 0:
                raise MemoryError(
                    f"No GPU8 workspace left for owners [{a},{b}) at "
                    f"{budget:g} GiB. The model and global graph must fit."
                )
            info = {}
            oom = False
            try:
                result = _attempt(
                    engine, m, a, b, xyz, types, size, ptr, j, lut, room, previous, retry, info
                )
            except torch.cuda.OutOfMemoryError:
                result, oom = None, True
            if result is None:
                again = None
                if oom:
                    # The exception traceback is gone. Flush unreachable state
                    # and restore a LUT possibly left dirty during expansion.
                    ooms += 1
                    gc.collect()
                    torch.cuda.empty_cache()
                    lut.fill_(-1)
                    if info.get("kind") == "original" and info.get("score") and retry is None:
                        again = 0  # one retry in the memory-saving path
                    elif info.get("count", 0) > 1:
                        again = info["count"] // 2
                if again is not None:
                    stack.append((a, b, previous, again))
                elif b - a == 1:
                    reason = "CUDA allocator OOM" if oom else "estimated workspace too large"
                    raise MemoryError(
                        f"GPU8 cannot fit owner {a} at {budget:g} GiB "
                        f"({reason}, workspace {room / _G:.4g} GiB, "
                        f"estimate {info.get('need', 0) / _G:.4g} GiB)"
                    )
                else:
                    mid = (a + b) // 2
                    score = info.get("score")
                    stack.extend(((mid, b, score, None), (a, mid, score, None)))
                    splits += 1
                retry_s += time.perf_counter() - before
                continue
            # Never retry a partial tally. Any failure here aborts this call.
            done = time.perf_counter()
            _commit(a, b, result, site, force, virial)
            del result
            torch.cuda.current_stream(device).synchronize()
            now = time.perf_counter()
            build_s += info["ready"] - before
            eval_s += done - info["ready"]
            tally_s += now - done
            next_owner = b
            accepted += 1
            smallest = min(smallest, b - a)
            kinds[info["kind"]] += 1
            fallback += int(
                info["kind"] == "stream"
                or info["kind"] == "stripe"
                and (
                    not engine.inner
                    or retry is not None
                    or info["count"] < min(engine.inner, info["nodes"])
                )
            )
            halo += info["nodes"] - (b - a)
            messages += info["messages"]
            peak_nodes = max(peak_nodes, info["nodes"])
            peak_edges = max(peak_edges, info["edges"])
            peak_cost = max(peak_cost, info["need"])
            if engine.verbose and (accepted == 1 or now - progress >= 35):
                print(
                    f"GPU8 {b}/{owners} owners, {accepted} domains, {splits} splits, "
                    f"{fallback} fallbacks, {ooms} OOM retries",
                    flush=True,
                )
                progress = now
    if next_owner != owners:
        raise ValueError("GPU8 partition did not cover all owners")
    engine.halo_ratio = halo / owners
    rec = dict(
        stage=f"gpu adaptive {accepted}/{accepted}",
        sec=time.perf_counter() - start,
        graph_s=graph_s,
        build_s=build_s,
        eval_s=eval_s,
        tally_s=tally_s,
        retry_s=retry_s,
        peak_nodes=peak_nodes,
        peak_edges=peak_edges,
        halo_ratio=engine.halo_ratio,
        message_ratio=messages / max(1, depth * owner_edges),
        vram_GiB=budget,
        budget_domains=accepted,
        budget_splits=splits,
        budget_oom=ooms,
        budget_fallback=fallback,
        budget_paths=kinds,
        min_owners=smallest,
        workspace_estimate_GiB=peak_cost / _G,
        gpu_GiB=torch.cuda.max_memory_allocated(device) / _G,
        rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    engine.profile.append(rec)
    if engine.verbose:
        print("STAGE", rec, flush=True)
