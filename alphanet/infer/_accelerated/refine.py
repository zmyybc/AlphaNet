"""Selective native FP64 replay of complete site-energy terms.

The observer flags a small pre-normalization amplitude in the atom-local
complex state, and optionally a message near the atan2 cut. A phase event
propagates through every later neighbor layer. A quantum-state event is
local to the final readout of that site. At the end of the forward pass
those site terms are masked out of *both* the energy and the first VJP.
They are differentiated afresh on their exact six-hop cones in FP64.

phase_layers limits the layers checked for new phase events. Propagation
always covers all subsequent layers, even when detection stops early.
The thresholds are empirical indicators, not error bounds. Changing the
selected sites changes roundoff. This does not smooth the trained potential.
"""

import copy
import math
import time

import torch


@torch.no_grad()
def install(m):
    if m.training or hasattr(m, "_fast_mode"):
        raise ValueError("Retain a native copy before configuring frozen AlphaNet")
    if getattr(m, "_guard30", None) is not None:
        raise ValueError("Already configured for selective FP64 evaluation")
    native = copy.deepcopy(m).eval().double().requires_grad_(False)
    native.complex_type = torch.complex128
    for layer in native.message_layers:
        layer.use_fused_ops = False
    # Keep the untouched model out of state_dict and all optimizers. Both
    # models must be on their final device and frozen before installation.
    m._guard30 = (native,)


class Observer:
    def __init__(self, core, qfloor, angle, phase_layers=None):
        self.core = core
        self.qfloor, self.angle = qfloor, angle
        self.q = self.crossed = None
        self.phase_layers = phase_layers
        self.layer = 0

    @torch.no_grad()
    def phase(self, phi, target, source, n):
        if not self.angle:
            return
        # j -> i changes receiver i. Later messages read both the local
        # residual state and the updated states of neighboring sources.
        if self.phase_layers is None or self.layer < self.phase_layers:
            edge = phi.detach().abs().amax(dim=1) >= (math.pi - self.angle)
            if self.crossed is not None:
                edge.logical_or_(self.crossed[source])
        else:
            edge = self.crossed[source]
        self.layer += 1
        count = target.new_zeros(n, dtype=torch.int32)
        count.index_add_(0, target, edge.to(torch.int32))
        nxt = count != 0
        if self.crossed is not None:
            nxt.logical_or_(self.crossed[:n])
        self.crossed = nxt

    @torch.no_grad()
    def quantum(self, norm):
        if self.qfloor:
            flag = norm[: len(self.core)].detach().amin(1) < self.qfloor
            if self.q is None:
                self.q = flag
            else:
                self.q.logical_or_(flag)

    def mask(self, site):
        if self.q is not None:
            self.core.logical_or_(self.q)
        if self.crossed is not None:
            self.core.logical_or_(self.crossed[: len(site)])
        # Save a private copy. Other slices of the parent mask are filled
        # on the same CUDA stream during subsequent domain passes.
        return site.masked_fill(self.core.clone(), 0.0)


def configure(options):
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - {
        "method",
        "qfloor",
        "angle",
        "phase_layers",
        "batch",
        "tile",
        "edge_budget",
    }:
        raise ValueError("Unknown refinement option")
    limits = dict(method="site", qfloor=0.10, angle=1.0e-5, batch=4, tile=4096)
    limits.update(options)
    layers = limits.get("phase_layers")
    if layers is not None and (type(layers) is not int or layers < 1):
        raise ValueError("phase_layers must be a positive integer or None")
    if (
        not 0 <= limits["qfloor"] < math.inf
        or not 0 <= limits["angle"] < math.pi
        or any(type(limits[k]) is not int or limits[k] < 1 for k in ("batch", "tile"))
    ):
        raise ValueError("Invalid sensitivity parameters")
    if type(limits.get("edge_budget", 0)) is not int or limits.get("edge_budget", 0) < 0:
        raise ValueError("Use a nonnegative integer edge_budget")
    if limits["method"] not in ("site", "branch"):
        raise ValueError("Unknown refinement method")
    if limits["method"] == "branch" and (
        not limits.get("edge_budget") or not limits["angle"] or layers is not None
    ):
        raise ValueError("Branch refinement requires an angle and an edge budget across all layers")
    return limits


def _batches(selected, xyz, size, ptr, j, lut, depth, settings):
    from alphanet.infer._accelerated.domains import _domain

    budget = settings.get("edge_budget", 0)
    if budget and len(j) > budget and len(selected) > settings["batch"]:
        # Sort only flagged centers. The order is an execution heuristic and
        # never participates in neighborhood selection or distance tests.
        k = torch.floor(xyz[selected].remainder(size) / 12.0).long()
        dims = torch.ceil(size / 12.0).long().clamp_min(1)
        label = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
        selected = selected[torch.argsort(label, stable=True)]

    def group(ids):
        data = _domain(0, len(ids), ptr, j, lut, depth, roots=ids)
        if budget and data[-1][-1] > budget and len(ids) > 1:
            # Split before allocating the wide FP64 tensors. The graph
            # buffers themselves and single-site cones must still fit.
            del data
            mid = len(ids) // 2
            yield from group(ids[:mid])
            yield from group(ids[mid:])
        else:
            yield ids, data

    for roots in selected.split(settings["batch"]):
        yield from group(roots)


@torch.no_grad()
def add(m, flags, xyz, types, size, ptr, j, lut, energy, force, virial, settings, cache=None):
    from alphanet.infer._accelerated.crystal_reference import LayerPrefix, ReadCore, ScalarTiles

    tic = time.perf_counter()
    selected = flags.nonzero().flatten().int()
    result = dict(
        refined_sites=len(selected),
        replay_groups=0,
        refine_s=time.perf_counter() - tic,
        settings=settings,
    )
    if not len(selected):
        return result
    (base,) = m._guard30
    # Work on a private copy so each call has its own layer prefix lengths.
    depth = len(base.message_layers)
    if cache and cache[0] is base and cache[1] == settings["tile"]:
        w = cache[2]
    else:
        w = copy.deepcopy(base).eval()
        w.lin = ScalarTiles(w.lin, 1, settings["tile"])
        for k in range(depth):
            w.message_layers[k] = LayerPrefix(w.message_layers[k], 1, True)
        w.last_layer = ReadCore(w.last_layer, 1)
        w.last_layer_quantum = ReadCore(w.last_layer_quantum, 1)
        w.eval()
        if cache is not None:
            cache[:] = [base, settings["tile"], w]
    peak = 0
    total = 0
    for roots, data in _batches(selected, xyz, size, ptr, j, lut, depth, settings):
        n = len(roots)
        rows, edges, src, dst, nr, ne = data
        total += ne[-1]
        peak = max(peak, ne[-1])
        result["replay_groups"] += 1
        if not ne[-1]:
            from alphanet.infer._accelerated.isolated import site_energy

            energy[roots] = site_energy(base, types[roots])
            continue
        w.lin.end = ne[depth]
        for k in range(depth):
            w.message_layers[k].end = ne[depth - k]
        w.last_layer.n = w.last_layer_quantum.n = n
        dr = xyz[src] - xyz[dst]
        dr -= (dr / size).round() * size
        data = dict(
            positions=xyz[rows],
            node_attrs=types[rows],
            edge_index=edges,
            vectors=dr,
            natoms=(len(rows), len(rows)),
        )
        with torch.enable_grad():
            _, e, g = w(data)
        energy[roots] = e[:n].detach()
        force.index_add_(0, dst, g)
        force.index_add_(0, src, g, alpha=-1.0)
        virial.addmm_(dr.T, g, alpha=-1.0)
        del data, e, g, dr, edges, src, dst, rows
    torch.cuda.synchronize()
    result.update(refine_s=time.perf_counter() - tic, peak_replay_edges=peak, total_replay_edges=total)
    return result
