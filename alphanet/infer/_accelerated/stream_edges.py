"""Bound expanded edge features to one tile for frozen first derivatives.

The two embedding passes and all message layers use the same tile partition.
Node features are the only cross-tile state besides the narrow geometry. No
exchange, neighbor mean, normalization or readout occurs inside a tile.
"""

import torch
from torch.autograd.function import once_differentiable

from alphanet.models.alphanet import _fused_ops


def partition(edges, size, total):
    # Compact all participating nodes, not only receivers. This lets backward
    # sum adjoints for senders that appear in multiple blocks of cross edges.
    blocks = []
    for lo in range(0, edges.shape[1], size):
        part = slice(lo, lo + size)
        edge = edges[:, part]
        if total > 8192 and edges.shape[1] > 2 * size:
            rows, idx = torch.unique(edge.flatten(), sorted=True, return_inverse=True)
            blocks.append((part, rows, idx.reshape_as(edge)))
        else:
            blocks.append((part, None, edge))
    return blocks


def _compute(model, layer, edges, node, radial, bounds, direction, frame):
    reduced = None
    if hasattr(model, "_radial_table"):
        from alphanet.infer._accelerated.hermite import lookup

        # In streamed LUT mode the compact argument holds the scalar distances.
        if layer is None:
            hidden = lookup(model, radial, 0, 176)
        else:
            hidden = None
            reduced = lookup(model, radial, 184, 32)
            radial = lookup(model, radial, 176, 8)
    else:
        hidden = model.radial_lin(radial) * bounds
    if layer is None:
        dr = direction if direction is not None else hidden.new_ones((hidden.size(0), 1))
        return (_fused_ops.fused_gather_product(node[0], hidden, dr, edges),)
    xh, vec, sij = node
    from alphanet.infer.fast_mliap import _weights

    weight = _weights(model, sij, frame, edges, bounds, hidden, radial, reduced)
    mask = bounds if getattr(model, "smooth_cutoff", False) else None
    from alphanet.infer._accelerated.tiled_message import _aggregate

    return _aggregate(layer, edges, xh, vec, radial, weight, direction, mask, False)


def _parts(inputs, part, rows, backward):
    out = []
    for k, x in enumerate(inputs):
        if x is None:
            out.append(None)
        else:
            if k < 4:
                t = x[part]
            else:
                t = x if rows is None else x.index_select(0, rows)
            out.append(t.detach().requires_grad_(backward and x.requires_grad))
    return out


def _accumulate(dest, rows, x):
    if rows is None:
        dest.add_(x)
    else:
        dest.index_add_(0, rows, x)


class _Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, model, layer, blocks, radial, bounds, direction, frame, *node):
        inputs = radial, bounds, direction, frame, *node
        ctx.meta = model, layer, blocks
        ctx.save_for_backward(*inputs)
        n, h = node[0].shape[0], model.hidden_channels
        if layer is None:
            out = (radial.new_zeros(n, 1 if direction is None else 3, h),)
        else:
            width = h + getattr(layer, "angle_dim", layer.chi1)
            out = (radial.new_zeros(n, width), radial.new_zeros(n, 3, h))
        for part, rows, edges in blocks:
            vals = _parts(inputs, part, rows, False)
            partials = _compute(model, layer, edges, vals[4:], *vals[:4])
            for dest, src in zip(out, partials):
                _accumulate(dest, rows, src)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *incoming):
        model, layer, blocks = ctx.meta
        inputs = ctx.saved_tensors
        active = [k for k, x in enumerate(inputs) if x is not None and x.requires_grad]
        grads = [torch.zeros_like(x) if k in active else None for k, x in enumerate(inputs)]
        for part, rows, edges in blocks:
            vals = _parts(inputs, part, rows, True)
            go = incoming if rows is None else tuple(g.index_select(0, rows) for g in incoming)
            with torch.enable_grad():
                out = _compute(model, layer, edges, vals[4:], *vals[:4])
                partials = torch.autograd.grad(out, [vals[k] for k in active], go)
            for k, v in zip(active, partials):
                if k < 4:
                    grads[k][part].copy_(v)
                else:
                    _accumulate(grads[k], rows, v)
            del out, vals, partials, go, v
        return None, None, None, *grads


def embeddings(model, blocks, z, z0, n, total, exchange, radial, bounds, direction):
    # The tabulated 176 channels and their derivatives already include the
    # cosine envelope. The scalarization path still multiplies by bounds.
    if hasattr(model, "_radial_table"):
        bounds = None
    emb = model.neighbor_emb
    neighbors = emb.ln_emb(emb.embedding(z))
    (ds,) = _Reduce.apply(model, None, blocks, radial, bounds, None, None, neighbors)
    s = (z0 + ds.squeeze(1))[:n]
    s0 = exchange(s)
    transformed = model.S_vector.lin1(s0)
    (sij,) = _Reduce.apply(model, None, blocks, radial, bounds, direction, None, transformed)
    sij = exchange(sij[:n].reshape(n, -1)).reshape(total, 3, model.hidden_channels)
    return s, s0, sij


def messages(model, layer, blocks, xh, vec, sij, radial, bounds, direction, frame):
    return _Reduce.apply(model, layer, blocks, radial, bounds, direction, frame, xh, vec, sij)


class _Nodes(torch.autograd.Function):
    """Checkpoint only the row-independent FTE and complex state update."""

    @staticmethod
    def forward(ctx, function, static, *node):
        ctx.meta = function, static
        ctx.save_for_backward(*node)
        out = [torch.empty_like(v) for v in node]
        for lo in range(0, len(node[0]), 8192):
            part = slice(lo, lo + 8192)
            for dest, value in zip(out, function(*static, *(v[part] for v in node))):
                dest[part].copy_(value)
        return tuple(out)

    @staticmethod
    @once_differentiable
    def backward(ctx, *incoming):
        function, static = ctx.meta
        node = ctx.saved_tensors
        grads = [torch.empty_like(x) if x.requires_grad else None for x in node]
        for lo in range(0, len(node[0]), 8192):
            part = slice(lo, lo + 8192)
            vals = [v[part].detach().requires_grad_(True) for v in node]
            with torch.enable_grad():
                out = function(*static, *vals)
                partials = torch.autograd.grad(out, vals, tuple(g[part] for g in incoming))
            for dst, val in zip(grads, partials):
                if dst is not None:
                    dst[part].copy_(val)
        return None, None, *grads


node_replay = _Nodes.apply
