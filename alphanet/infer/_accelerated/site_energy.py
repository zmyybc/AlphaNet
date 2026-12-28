"""Single-rank site decomposition for frozen AlphaNet on one CUDA device.

Let T[d] contain the centers and all their predecessors within d edges. For L
message layers the first layer reads s0 and Sij on T[L]. Sij consumes s0 on
T[L+1], which in turn needs species on T[L+2]. With L=4 this is a six-hop
dependency cone. A single reverse pass differentiates only the center energies
but contributes to every directed edge in the cone, including periodic images.

Use spatially contiguous center blocks. Each call rebuilds the CSR and each
block's cone from the current graph. No hidden states span different blocks.
"""

import resource
import time
from contextlib import nullcontext

import numpy as np
import torch

from alphanet.infer._accelerated.hermite import lookup
from alphanet.infer._accelerated.stream_edges import _Reduce, node_replay
from alphanet.infer._accelerated.tiled_message import tiled_layer
from alphanet.infer.fast_mliap import _node_update, _weights
from alphanet.models.alphanet import scatter
from alphanet.models.moment import has_moments, torch_moment
from alphanet.models.phase import envelope as cutoff_envelope
from alphanet.models.phase import weight_sum


def _csr(n, edges):
    """Index all incoming edge lists once. Leave input order and rij intact."""
    j, i = edges
    if max(n, len(i)) >= 2**31:
        raise OverflowError("ConeEngine expects 32-bit atom and directed edge counts")
    if i.size and (i.min() < 0 or j.min() < 0 or i.max() >= n or j.max() >= n):
        raise ValueError("Map ghost atoms to their single-rank owners first")
    # Avoid a full-graph boolean temporary on the sorted ML-IAP fast path.
    stride = 1 << 22
    perm = None
    for a in range(0, len(i) - 1, stride):
        b = min(len(i) - 1, a + stride)
        if (i[a + 1 : b + 1] < i[a:b]).any():
            perm = np.argsort(i, kind="stable")
            break
    ptr = np.searchsorted(i, np.arange(n + 1, dtype=i.dtype), sorter=perm)
    return ptr.astype(np.int32), perm


def _edge_ids(frontier, ptr, perm):
    """Expand disjoint incoming CSR ranges, also handling zero degrees."""
    if not len(frontier):
        return np.empty(0, dtype=np.int32)
    start = ptr[frontier]
    end = ptr[frontier + 1]
    count = end - start
    total = int(count.sum())
    if total == int(end[-1] - start[0]):
        ids = np.arange(start[0], end[-1], dtype=np.int32)
    else:
        offset = end - np.cumsum(count, dtype=np.int32)
        ids = np.repeat(offset, count)
        ids += np.arange(total, dtype=np.int32)
    return ids if perm is None else perm[ids].astype(np.int32, copy=False)


def _cone(a, b, depth, edges, ptr, perm, lut):
    """Sort local atoms and edges by first BFS visit, yielding nested prefixes.

    Each receiver is expanded once, so edge IDs within a cone are unique even
    if several periodic images share the same (sender, receiver) owner IDs.
    """
    front = np.arange(a, b, dtype=np.int32)
    lut[front] = np.arange(len(front), dtype=np.int32)
    rings, parts = [front], []
    nr, ne = [len(front)], [0]
    for _ in range(depth + 2):
        ids = _edge_ids(front, ptr, perm)
        senders = edges[0, ids]
        front = np.unique(senders[lut[senders] < 0])
        lut[front] = np.arange(nr[-1], nr[-1] + len(front), dtype=np.int32)
        rings.append(front)
        parts.append(ids)
        nr.append(nr[-1] + len(front))
        ne.append(ne[-1] + len(ids))
    rows = np.concatenate(rings)
    ids = np.concatenate(parts)
    local = np.empty((2, len(ids)), dtype=np.int32)
    for k in range(2):
        local[k] = lut[edges[k, ids]]
    lut[rows] = -1
    return rows, ids, local, nr, ne


def _tiles(local, edges, ne, n, tile):
    """Reuse compact tile mappings across all shrinking edge prefixes.

    Each cut is an end of a complete receiver ring. Never use the extra rows
    from a longer prefix after shrinking the node input to a smaller prefix.
    """
    cuts = sorted(set(ne))
    if ne[-1] <= tile:
        return {e: [(slice(0, e), None, edges[:, :e])] if e else [] for e in cuts}
    device = edges.device
    if isinstance(local, torch.Tensor):
        by_end = {}
        for e in cuts:
            by_end[e] = [
                (slice(s, min(e, s + tile)), None, edges[:, s : min(e, s + tile)])
                for s in range(0, e, tile)
            ]
        return by_end
    seen = np.zeros(n, dtype=bool)
    lut = np.empty(n, dtype=np.int32)
    blocks, by_end = [], {0: []}
    start = 0
    for limit in cuts:
        while start < limit:
            stop = min(start + tile, limit)
            part = slice(start, stop)
            pair = local[:, part]
            seen[pair] = True
            rows = np.flatnonzero(seen)
            seen[rows] = False
            lut[rows] = np.arange(len(rows), dtype=np.int32)
            idx = torch.as_tensor(lut[pair], device=device, dtype=torch.long)
            blocks.append((part, torch.as_tensor(rows, device=device), idx))
            start = stop
        by_end[limit] = blocks.copy()
    return by_end


def _frame(model, r, dist, direction, receivers, n, info=None):
    # Compute the differentiable receiver mean once on complete lists before
    # tiling the additive sums. Every shorter prefix includes whole lists.
    width = getattr(model, "phase_width", 0.0)
    bounds = cutoff_envelope(dist, model.cutoff, width, torch, getattr(model, "cinf", False))[:, None]
    if getattr(model, "smooth_cutoff", False):
        count = weight_sum(
            scatter(bounds, receivers, dim=0, dim_size=n),
            model.eps,
            width,
            torch,
            getattr(model, "cinf", False),
        )
        mean = scatter(r * bounds, receivers, dim=0, dim_size=n) / count
    elif info is not None and info[1][5]:
        from alphanet.infer._accelerated.sorted_receivers import reduce

        mean = reduce(r, receivers, info[0], n, True, info[1])
    else:
        mean = scatter(r, receivers, dim=0, dim_size=n, reduce="mean")
    cross = torch.cross(r, mean[receivers], dim=-1)
    frame = torch.stack((direction, cross, torch.cross(direction, cross, dim=-1)), -1)
    return bounds, frame


@torch.enable_grad()
def _evaluate(
    model,
    species,
    local,
    vectors,
    nr,
    ne,
    tile,
    shrink,
    cache="stream",
    direct_layers=2,
    observer=None,
    sorted_receivers=False,
):
    depth, core = len(model.message_layers), nr[0]
    if not shrink:
        nr = [nr[-1]] * len(nr)
        ne = [0] + [ne[-1]] * (len(ne) - 1)
    device = model.a.device
    z = torch.as_tensor(species, device=device, dtype=torch.long)
    if not ne[-1]:
        from alphanet.infer._accelerated.isolated import site_energy

        result = site_energy(model, z[:core])
        if isinstance(local, torch.Tensor):
            return result, result.new_empty((0, 3))
        return result.cpu().numpy(), np.empty((0, 3), np.float32)
    edges = torch.as_tensor(local, device=device, dtype=torch.long)
    r = torch.as_tensor(vectors, device=device, dtype=torch.float32).requires_grad_()
    original = r
    rows67 = getattr(model, "_rows67", None)
    info67 = None
    if rows67:
        if tile or not shrink or getattr(model, "smooth_cutoff", False):
            raise ValueError("Use rows67 with direct shrinking hard-cutoff domains")
        from alphanet.infer._accelerated.sorted_receivers import expose, sorted_rows

        edges, r, ptr67 = sorted_rows(edges.contiguous(), r, nr[depth + 1], sorted_receivers)
        info67 = ptr67, rows67
    dist = r.norm(dim=1)
    direction = r / (dist[:, None] + model.eps)
    z0 = model.z_emb_ln(model.z_emb(z))
    # The extra outer hop contributes only through neighbor_emb. S_vector needs
    # its source states before the result can be shortened to T[depth].
    ms = ne[depth + 1]
    table = hasattr(model, "_radial_table")
    stash = hasattr(model, "_stash17")
    res = hasattr(model, "_res18")
    predict = res or getattr(model, "_predict60", False)
    center66 = getattr(model, "_center66", None)
    if predict or center66 is not None:
        from alphanet.infer._accelerated.activation_cache import predictive

        if tile:
            raise ValueError("Use res16 only on direct domains")
        density = model._grid_density
        bins = (dist[: ne[depth]].detach() * density + 0.5).to(torch.int32).clamp_(0, 5 * density)
    if stash:
        from alphanet.infer._accelerated.activation_cache import packing

        if tile:
            raise ValueError("Activation packing is for direct domains")
    if table:
        radius, envelope = dist, None
    else:
        radius = model.radial_emb(dist)
        envelope = cutoff_envelope(
            dist, model.cutoff, getattr(model, "phase_width", 0.0), torch, getattr(model, "cinf", False)
        )[:, None]
    if hasattr(model, "_emb16"):
        if tile or not table:
            raise ValueError("Fused embeddings require an untiled domain with +lut")
        from alphanet.infer._accelerated.embedding import embeddings

        s0, sij = embeddings(
            model, z, z0, edges, dist, direction, nr[depth + 1], nr[depth], ms, model._emb16, info67
        )
    elif tile:
        blocks = _tiles(local, edges, ne, len(z), tile)
        emb = model.neighbor_emb
        neighbors = emb.ln_emb(emb.embedding(z))
        (ds,) = _Reduce.apply(model, None, blocks[ne[-1]], radius, envelope, None, None, neighbors)
        s0 = (z0 + ds.squeeze(1))[: nr[depth + 1]]
        (sij,) = _Reduce.apply(
            model,
            None,
            blocks[ms],
            radius[:ms],
            None if table else envelope[:ms],
            direction[:ms],
            None,
            model.S_vector.lin1(s0),
        )
        del ds, neighbors
    else:
        hidden = lookup(model, dist, 0, 176) if table else envelope * model.radial_lin(radius)
        s0 = model.neighbor_emb(z, z0, edges, hidden, True)[: nr[depth + 1]]
        sij = model.S_vector(s0, direction[:ms].unsqueeze(-1), edges[:, :ms], hidden[:ms], True)
    s = s0[: nr[depth]]
    sij = sij[: len(s)]
    vec = s.new_zeros(len(s), 3, model.hidden_channels)
    prefix = getattr(model, "_core42", False)
    qsites = core if prefix else nr[depth - 1]
    qr, qi = (z0[:qsites] @ model.kernel1).chunk(2, -1)
    m = ne[depth]
    bounds, frame = _frame(model, r[:m], dist[:m], direction[:m], edges[1, :m], nr[depth - 1], info67)
    per_tile_weights = tile > 0 and cache == "stream"
    if not per_tile_weights:
        # All layers use prefixes of the first layer's complete directed edges.
        # Keep one differentiable descriptor. Its VJP sees the sum of all layer
        # contributions, including both endpoint projections and the frame.
        if table:
            radial = lookup(model, dist[:m], 176, 8)
            reduced = lookup(model, dist[:m], 184, 32)
            features = None
        else:
            radial, reduced = radius[:m], None
            features = bounds * model.radial_lin(radial) if tile else hidden[:m]
        if getattr(model, "_emit54", None) is not None:
            from alphanet.infer._accelerated.descriptor_split import generate

            weight, scale54, split54 = generate(model, sij, frame, edges[:, :m], bounds, reduced)
        else:
            with packing(model) if stash else nullcontext():
                weight = _weights(model, sij, frame, edges[:, :m], bounds, features, radial, reduced)
        del reduced, features
    shared = None
    chunk75 = getattr(model, "_chunk75", 0)
    if chunk75:
        from alphanet.infer._accelerated.workspace import Work
    if hasattr(model, "_chain24"):
        if tile or res or stash:
            raise ValueError("Shared direction projections require a direct, unpacked domain")
        from alphanet.infer._accelerated.chained_projection import prepare, project

        if center66 is not None:
            # Earlier uncentered stages consume the original descriptor.
            # Convert only the shorter surviving prefix, exactly once.
            shared = prepare(weight, 0) if model._center66_start else ()
        elif getattr(model, "_emit54", None) is not None:
            shared = scale54, split54
            del scale54, split54
        else:
            shared = () if hasattr(model, "_split43") else prepare(weight, model._chain24)
            if hasattr(model, "_emit54"):
                from alphanet.infer._accelerated.descriptor_split import Signal

                weight = Signal.apply(weight)
    rope = None
    for k, layer in enumerate(model.message_layers):
        d = depth - k
        m, c = ne[d], nr[d - 1]
        if per_tile_weights:
            stream = model, blocks[m], sij[: nr[d]], bounds[:m], frame[:m]
            radial_k, weight_k = radius[:m], None
            message_tile = 0
        else:
            stream = None
            radial_k, weight_k = radial[:m], weight[:m]
            direct = cache == "direct" or (cache == "mixed" and d <= direct_layers)
            message_tile = 0 if direct else tile
        mask = bounds[:m] if getattr(model, "smooth_cutoff", False) else None
        guard = (
            packing(model, dist[:m], layer, len(s))
            if stash
            else predictive(layer, bins[:m])
            if predict
            else nullcontext()
        )
        projected = None
        if chunk75:
            projected = Work(weight, ne[d - 1], shared, bins[:m] if predict else None)
            weight_k = None
        elif shared is not None:
            cache50 = [] if getattr(model, "_scale50", False) else None
            if center66 is not None and k == model._center66_start:
                from alphanet.infer._accelerated.descriptor_split import Signal
                from alphanet.infer._accelerated.radial_anchors import prepare as center_pack

                shared = center_pack(weight, bins[:m], center66)
                weight = Signal.apply(weight)
            if hasattr(layer.dir_proj, "_slope63") or hasattr(layer.dir_proj, "_center66"):
                state = (*shared, cache50, bins[:m])
            else:
                state = shared if cache50 is None else (*shared, cache50)
            projected, weight = project(weight, layer.dir_proj, ne[d - 1], state)
            del state
            if cache50 is not None:
                projected = projected, cache50
            weight_k = None
            if d == 1:
                # The forward-only split representation has no use in backward.
                del weight
                shared = None
        ordered = expose(*info67) if rows67 else nullcontext()
        with guard, ordered:
            phase, ds, dv = tiled_layer(
                layer,
                s,
                vec,
                edges[:, :m],
                radial_k,
                weight_k,
                direction[:m],
                rope,
                mask,
                message_tile,
                False,
                stream,
                projected,
                observer,
                receivers=c if prefix else None,
                last=prefix and d == 1,
            )
        if chunk75:
            weight = projected.prefix
            if d == 1:
                del weight
                shared = None
        del projected
        # The complex state is atom-local. Both residuals use receiver rows.
        static = model.FTEs[k], model.kernels_real[k], model.kernels_imag[k], model.eps
        inputs = s[:c] + ds[:c], vec[:c] + dv[:c], qr[:c], qi[:c]
        if tile:
            s, vec, qr, qi = node_replay(_node_update, static, *inputs)
        else:
            s, vec, qr, qi = _node_update(*static, *inputs, observer=observer)
        rope = None if phase is None else phase[:c]
        del inputs, ds, dv, phase
    head = model.last_layer(s[:core])
    head = head + model.last_layer_quantum(torch.cat((qr[:core], qi[:core]), -1)) / model.chi1
    site = model.a[z[:core]] * head.squeeze(-1) + model.b[z[:core]]
    if has_moments(model):
        # The first shell already contains all images of the owned atoms.
        m = ne[1]
        if sorted_receivers and r.is_cuda and r.dtype == torch.float32:
            from alphanet.infer._accelerated.moment_kernel import sorted_moment

            shell = sorted_moment
        else:
            shell = torch_moment
        site = site + shell(model, r[:m], dist[:m], edges[1, :m], nr[0])[:core]
    if observer is not None:
        site = observer.mask(site)
    (grad,) = torch.autograd.grad(site.sum(), original)
    if isinstance(local, torch.Tensor):
        return site.detach(), grad
    return site.detach().cpu().numpy(), grad.cpu().numpy()


class ConeEngine:
    """Drop-in evaluator for HostPotential. Set tile=0 for a small untiled test.

    With tile>0 every mode streams the two embeddings and replays node updates.
    "stream" also rebuilds descriptors per message tile. "weights" caches one
    descriptor and checkpoints all message tiles. "direct" caches the descriptor
    and saves full message activations. "mixed" executes the final direct_layers
    stages directly, checkpointing earlier, larger stages. Omit +jac in the
    model mode to recompute the scalarization derivatives instead of saving
    them. With tile=0 no stage is tiled and cache has no effect.

    shrink=False provides a full-cone reference with the same center readout.
    """

    def __init__(
        self, block=8192, verbose=False, tile=262144, shrink=True, cache="stream", direct_layers=2
    ):
        if block <= 0 or tile < 0:
            raise ValueError("Require block > 0 and tile >= 0")
        if cache not in ("stream", "weights", "direct", "mixed"):
            raise ValueError("Unknown cache mode. Use stream, weights, direct or mixed")
        if not isinstance(direct_layers, int) or direct_layers < 0:
            raise ValueError("direct_layers must be a nonnegative integer")
        self.block, self.verbose = block, verbose
        self.tile, self.shrink = tile, shrink
        self.cache, self.direct_layers = cache, direct_layers
        self.profile, self.halo_ratio = [], 0.0

    def __call__(self, model, z, edges, vectors):
        if not (
            model.hidden_channels == 176
            and model._fast_mode in ("fp3", "phase")
            and not model.training
            and model.a.is_cuda
            and model.a.dtype == torch.float32
        ):
            raise ValueError("ConeEngine requires frozen AlphaNet with phase or fp3")
        if torch.is_inference_mode_enabled() or torch.is_autocast_enabled():
            raise ValueError("ConeEngine requires first derivatives and no autocast")
        start = time.perf_counter()
        n, depth = len(z), len(model.message_layers)
        edges, vectors = np.asarray(edges), np.asarray(vectors)
        if (
            n < 1
            or depth < 1
            or edges.ndim != 2
            or edges.shape[0] != 2
            or edges.dtype not in (np.int32, np.int64)
            or vectors.shape != (edges.shape[1], 3)
        ):
            raise ValueError("Expected a nonempty model and graph with owner indices and rij")
        ptr, perm = _csr(n, edges)
        lut = np.full(n, -1, dtype=np.int32)
        energy = np.empty(n, dtype=np.float64)
        dr = np.zeros(vectors.shape, dtype=np.float64)
        self.profile = []
        count = (n + self.block - 1) // self.block
        report = time.perf_counter()
        csr_s = report - start
        build_s = eval_s = scatter_s = 0.0
        halos = msg_edges = peak_atoms = peak_edges = 0
        for step, a in enumerate(range(0, n, self.block), 1):
            b = min(n, a + self.block)
            t0 = time.perf_counter()
            rows, ids, local, nr, ne = _cone(a, b, depth, edges, ptr, perm, lut)
            halos += len(rows) - (b - a)
            msg_edges += sum(ne[1 : depth + 1]) if self.shrink else depth * len(ids)
            peak_atoms = max(peak_atoms, len(rows))
            peak_edges = max(peak_edges, len(ids))
            t1 = time.perf_counter()
            site, grad = _evaluate(
                model,
                z[rows],
                local,
                vectors[ids],
                nr,
                ne,
                self.tile,
                self.shrink,
                self.cache,
                self.direct_layers,
            )
            t2 = time.perf_counter()
            energy[a:b] = site
            # IDs are unique in one cone. Overlaps across cones are additive.
            dr[ids] += grad
            del rows, ids, local, grad, site
            t3 = time.perf_counter()
            build_s += t1 - t0
            eval_s += t2 - t1
            scatter_s += t3 - t2
            if step == count or (self.verbose and (step == 1 or t3 - report > 25.0)):
                self.halo_ratio = halos / b
                row = dict(
                    stage=f"cones {step}/{count}",
                    sec=round(t3 - start, 4),
                    elapsed=round(t3 - start, 4),
                    csr_s=round(csr_s, 4),
                    build_s=round(build_s, 4),
                    eval_io_s=round(eval_s, 4),
                    scatter_s=round(scatter_s, 4),
                    hops=depth + 2,
                    tile=self.tile,
                    shrink=self.shrink,
                    halo_ratio=self.halo_ratio,
                    cache=self.cache,
                    direct_layers=self.direct_layers,
                    peak_atoms=peak_atoms,
                    peak_edges=peak_edges,
                    message_edges=msg_edges,
                    message_ratio=msg_edges / max(1, depth * len(vectors)),
                    rss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
                    gpu_GiB=round(torch.cuda.max_memory_allocated(model.a.device) / 2**30, 2),
                )
                if step == count:
                    self.profile.append(row)
                if self.verbose:
                    print("STAGE", row, flush=True)
                    report = t3
        return energy, dr
