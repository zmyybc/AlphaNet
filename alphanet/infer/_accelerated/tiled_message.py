"""Bound the *per-layer* edge workspace during frozen force inference.

The input edge descriptor is reused across layers. Only additive reductions
are tiled. LayerNorm, the rotation and MPI stay outside the tile loop.
"""

import torch
from torch.autograd.function import once_differentiable

from alphanet.models.alphanet import _fused_ops
from alphanet.models.fte import scalar_channels, vector_message


def _aggregate(
    layer, edges, xh, vec, radial, weight, direction, mask, full, projected=None, observer=None
):
    from alphanet.infer._accelerated.radial_gate import radial_gate

    if getattr(layer, "_joint", False):
        from alphanet.infer._accelerated.message_gate import joint_aggregate

        if projected is None:
            projected = layer.dir_proj(weight)
        return joint_aggregate(layer, xh, vec, radial, projected, direction, edges, mask, observer)
    if projected is not None:
        raise ValueError("Precomputed direction requires a joint message")
    rbfh = radial_gate(layer, radial, layer.dir_proj(weight))
    if getattr(layer, "_use_seg", False):
        from alphanet.infer._accelerated.segment import segment_aggregate

        return segment_aggregate(layer, xh, vec, rbfh, direction, edges, mask)
    if getattr(layer, "_use_phase_aggregate", False):
        from alphanet.infer._accelerated.phase_aggregate import phase_aggregate

        return phase_aggregate(layer, xh, vec, rbfh, direction, edges, mask)
    if full:
        return _fused_ops.fused_equi_message(layer, xh, vec, rbfh, direction, edges, None)
    j, i = edges
    h = layer.hidden_channels
    x = xh[:, :h].index_select(0, j) * rbfh[:, :h]
    scalar = torch.cat((layer._scalar_message(x, rbfh), x), -1)
    if mask is not None:
        scalar = scalar * mask
    dx = scalar.new_zeros((xh.shape[0], scalar.size(1))).index_add_(0, i, scalar)
    dv = _fused_ops.fused_vector_message(xh, vec, rbfh, direction, edges, mask)
    return dx, dv


class _TiledSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, layer, tile, full, edges, xh, vec, radial, weight, direction, mask):
        ctx.meta = layer, tile, full
        ctx.save_for_backward(edges, xh, vec, radial, weight, direction, mask)
        width = getattr(layer, "angle_dim", layer.chi1) + layer.hidden_channels
        dx = xh.new_zeros((xh.shape[0], width))
        dv = torch.zeros_like(vec)
        for start in range(0, radial.shape[0], tile):
            k = slice(start, start + tile)
            a, b = _aggregate(
                layer,
                edges[:, k],
                xh,
                vec,
                radial[k],
                weight[k],
                direction[k],
                None if mask is None else mask[k],
                full,
            )
            dx.add_(a)
            dv.add_(b)
        return dx, dv

    @staticmethod
    @once_differentiable
    def backward(ctx, gdx, gdv):
        layer, tile, full = ctx.meta
        edges, xh, vec, radial, weight, direction, mask = ctx.saved_tensors
        # The node derivatives sum over all outgoing edge tiles. Edge gradients
        # occupy disjoint slices in the original order, including ghost edges.
        inputs = [xh, vec, radial, weight, direction, mask]
        grads = [torch.zeros_like(x) if x is not None and x.requires_grad else None for x in inputs]
        active = [i for i, g in enumerate(grads) if g is not None]
        for start in range(0, radial.shape[0], tile):
            k = slice(start, start + tile)
            parts = [
                None if x is None else (x if i < 2 else x[k]).detach().requires_grad_(i in active)
                for i, x in enumerate(inputs)
            ]
            with torch.enable_grad():
                outs = _aggregate(layer, edges[:, k], *parts, full)
                partial = torch.autograd.grad(outs, [parts[i] for i in active], (gdx, gdv))
            for i, g in zip(active, partial):
                if i < 2:
                    grads[i].add_(g)
                else:
                    grads[i][k].copy_(g)
            del partial, parts, outs, g
        return None, None, None, None, *grads


def tiled_layer(
    layer,
    x,
    vec,
    edges,
    radial,
    weight,
    direction,
    rope,
    mask,
    tile,
    full,
    stream=None,
    projected=None,
    observer=None,
    receivers=None,
    last=False,
):
    if projected is not None and (stream is not None or tile):
        raise ValueError("A precomputed projection needs an untiled layer")
    if rope is not None:
        rc, rs = rope.chunk(2, -1)
        xr, xi = x.chunk(2, -1)
        x = torch.cat((xr * rc - xi * rs, xr * rs + xi * rc), -1)
    xh = layer.x_proj(layer.x_layernorm(x))
    full = (
        full
        and mask is None
        and not getattr(layer, "smooth_angle", False)
        and not getattr(layer, "phase_width", 0.0)
        and not getattr(layer, "smooth_cutoff", False)
    )
    if stream is not None:
        from alphanet.infer._accelerated.stream_edges import messages

        model, blocks, sij, bounds, frame = stream
        dx, dv = messages(model, layer, blocks, xh, vec, sij, radial, bounds, direction, frame)
    elif tile:
        dx, dv = _TiledSum.apply(layer, tile, full, edges, xh, vec, radial, weight, direction, mask)
    else:
        dx, dv = _aggregate(
            layer, edges, xh, vec, radial, weight, direction, mask, full, projected, observer
        )
    if receivers is not None:
        dx, dv = dx[:receivers], dv[:receivers]
    normalized = getattr(layer, "normalized_fte", False)
    if normalized:
        dv = vector_message(dv, layer.inv_sqrt_h, torch)
    if layer.has_norm_before_flag:
        dx = layer.dx_layer_norm(dx)
    dx, ds = dx.split((getattr(layer, "angle_dim", layer.chi1), layer.hidden_channels), -1)
    if normalized and not layer.has_norm_before_flag:
        ds = scalar_channels(ds, layer.inv_sqrt_h, torch)
    if last:
        # Preserve every phase contribution through the joint LayerNorm
        # above. The cosine and sine would only feed another message layer.
        return None, ds, dv
    if layer.has_norm_after_flag:
        dx = layer.dx_layer_norm(dx)
    dx = layer.scale2(dx)
    return torch.cat((dx.cos(), dx.sin()), -1), ds, dv
