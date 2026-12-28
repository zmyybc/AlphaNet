"""Frozen gate, messages and first diagonal projection with a shared VJP.

Only the direction projection needs to survive until the reverse pass. Replay
the 8-input radial gate and accumulate the first diagonal linear's input
gradient directly into the message kernel's [E, 3*H] gradient buffer.
"""

import torch
import triton
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.phase_aggregate import _launch
from alphanet.infer._accelerated.phase_kernel import _Phase
from alphanet.infer._accelerated.projection_tiles import add_transpose_, linear
from alphanet.infer._accelerated.radial_gate import _gate


def _rebuild(radial, projected, w, bias):
    e, width = projected.shape
    gate = torch.empty_like(projected)
    if e:
        _gate[(triton.cdiv(e, 16), triton.cdiv(width, 128))](
            radial, projected, w, bias, gate, radial, projected, e, width, False, 16, 128, num_warps=4
        )
    return gate


class _Joint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, vec, radial, projected, direction, i, j, mask, w, bias, q, qb, seg):
        ctx.save_for_backward(x, vec, radial, projected, direction, i, j, mask, w, bias, q)
        gate = _rebuild(radial, projected, w, bias)
        n, _, h = vec.shape
        outputs = (x.new_empty((gate.size(0), h)), x.new_zeros((n, h)), torch.zeros_like(vec))
        if seg:
            from alphanet.infer._accelerated.segment import forward_segment

            forward_segment(x, vec, gate, direction, i, j, mask, outputs)
        else:
            _launch((x, vec, gate, direction, i, j, mask), outputs)
        return (*outputs, linear(gate, q, qb))

    @staticmethod
    @once_differentiable
    def backward(ctx, ge, gs, gv, gpre):
        x, vec, radial, projected, direction, i, j, mask, w, bias, q = ctx.saved_tensors
        dx, dv = torch.zeros_like(x), torch.zeros_like(vec)
        dr = torch.empty_like(direction)
        dm = torch.empty_like(mask) if mask is not None else None
        grad_r = torch.empty_like(radial)
        # This buffer has two disjoint lifetimes on the same stream. It holds
        # B = gate(R) * D for the messages, then dL/dD for the caller.
        scratch = _rebuild(radial, projected, w, bias)
        e, width = projected.shape
        if e:
            db = torch.empty_like(projected)
            _launch(
                (x, vec, scratch, direction, i, j, mask),
                (ge.contiguous(), gs.contiguous(), gv.contiguous()),
                (dx, dv, db, dr, dm),
            )
            # Only the first linear consumes B. The two narrow layers of the
            # diagonal MLP have already contributed their VJP to gpre.
            add_transpose_(db, gpre.contiguous(), q)
            _gate[(e, 1)](
                radial,
                projected,
                w,
                bias,
                db,
                grad_r,
                scratch,
                e,
                width,
                True,
                1,
                triton.next_power_of_2(width),
                num_warps=4,
            )
        return dx, dv, grad_r, scratch, dr, None, None, dm, None, None, None, None, None


def joint_aggregate(layer, xh, vec, radial, projected, direction, edges, mask=None, observer=None):
    """Equivalent to phase_aggregate with a frozen radial gate and phase kernel."""
    if (
        layer.training
        or torch.is_autocast_enabled()
        or layer.reduce_mode != "sum"
        or not hasattr(layer, "_gate_w")
        or not hasattr(layer, "_phase_w")
    ):
        raise ValueError("Joint reduction requires a frozen phase model with +gate")
    if getattr(layer, "_chunk75", 0):
        from alphanet.infer._accelerated.workspace import Work

        if not isinstance(projected, Work):
            raise ValueError("Chunked AlphaNet needs a packed direct domain")
        conv, summed, dv, pre = projected.run(layer, xh, vec, radial, direction, edges, mask)
        return _finalize(layer, conv, summed, dv, pre, edges[0], edges[1], None, observer, len(xh))
    cache50 = None
    if isinstance(projected, tuple):
        projected, cache50 = projected
    n, h, e = xh.size(0), layer.hidden_channels, projected.size(0)
    if (
        xh.shape != (n, 3 * h)
        or vec.shape != (n, 3, h)
        or radial.shape != (e, 8)
        or projected.shape != (e, 3 * h)
        or direction.shape != (e, 3)
        or edges.shape != (2, e)
        or layer._gate_w.shape != (8, 3 * h)
        or edges.device != xh.device
        or edges.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid inputs for joint gate and message reduction")
    xs = (xh, vec, radial, projected, direction, mask)
    if not xh.is_cuda or any(
        t is not None and (t.dtype != torch.float32 or t.device != xh.device) for t in xs
    ):
        raise ValueError("Use CUDA FP32 inputs on one device")
    if mask is not None and mask.numel() != e:
        raise ValueError("Expected one mask value per edge")
    source, target = edges
    m = mask.reshape(-1).contiguous() if mask is not None else None
    q, act, out = layer.diagonal
    op = _Joint
    setting = layer._use_seg
    if getattr(layer, "_transpose13", False) and m is None:
        from alphanet.infer._accelerated.joint_transpose import FrontTranspose, Transpose

        op = Transpose
        if getattr(layer, "_front14", None) is not None:
            op, setting = FrontTranspose, layer._front14
            if getattr(layer, "_res18", False):
                from alphanet.infer._accelerated.activation_cache import active

                if active.get() is not None:
                    bins, _, base = active.get()
                    setting = setting, bins, base
        if getattr(layer, "_trans18", None) is not None:
            from alphanet.infer._accelerated.transpose import Transpose18

            op = Transpose18
            setting = layer._use_seg, layer._front14, layer._trans18, layer._first18
            if cache50 is not None:
                setting = (*setting, cache50)
    xe, summed, dv, pre = op.apply(
        xh.contiguous(),
        vec.contiguous(),
        radial.contiguous(),
        projected.contiguous(),
        direction.contiguous(),
        target.contiguous(),
        source.contiguous(),
        m,
        layer._gate_w,
        layer.rbf_proj.bias,
        q.weight,
        q.bias,
        setting,
    )
    conv = linear(xe, layer._phase_w, layer._phase_b)
    return _finalize(layer, conv, summed, dv, pre, source, target, m, observer, n)


def _finalize(layer, conv, summed, dv, pre, source, target, m, observer, n):
    _, act, out = layer.diagonal
    diagonal = out(act(pre))
    phase = _Phase.apply(
        conv.contiguous(),
        diagonal.contiguous(),
        layer._phase_u.contiguous(),
        layer._phase_v.contiguous(),
        layer.fc_mps.bias.contiguous(),
        getattr(layer, "smooth_angle", False),
        getattr(layer, "phase_width", 0.0),
        getattr(layer, "cinf", False),
    )
    if observer is not None:
        # A radial envelope can hide the discontinuity of an unwrapped phase.
        adjusted = observer.phase(phase, target, source, n)
        if adjusted is not None:
            phase = adjusted
    if m is not None:
        phase = phase * m[:, None]
    info = None
    if getattr(layer, "_rows67", False):
        from alphanet.infer._accelerated.sorted_receivers import active

        info = active.get()
    if info is not None and info[1][5]:
        from alphanet.infer._accelerated.sorted_receivers import reduce

        node_phase = reduce(phase, target, info[0], n, False, info[1])
    else:
        node_phase = phase.new_zeros((n, phase.size(1))).index_add_(0, target, phase)
    return torch.cat((node_phase, summed), -1), dv
