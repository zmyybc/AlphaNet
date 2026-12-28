"""Frozen first-order FP32 message reduction compatible with folded phases.

phase_aggregate(layer, xh, vec, rbfh, direction, edges, mask) takes the two
post-projection tensors and returns (dx, dvec) before node normalization.
The layer's _scalar_message can be the folded PyTorch or Triton implementation.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _messages(
    X,
    V,
    B,
    R,
    I,
    J,
    M,
    XE,
    XS,
    VS,
    DX,
    DV,
    DB,
    DR,
    DM,
    H: tl.constexpr,
    S3: tl.constexpr,
    SH: tl.constexpr,
    MASK: tl.constexpr,
    BWD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program owns a full edge, including all its channel derivatives.
    # Only node updates require atomics, and no edge gather cache is written.
    e = tl.program_id(0).to(tl.int64)
    i = tl.load(I + e)
    j = tl.load(J + e)
    h = tl.arange(0, BLOCK)
    valid = h < H
    src = j * (3 * H) + h
    dst = i * (3 * H) + h
    off = e * (3 * H) + h
    if MASK:
        mask = tl.load(M + e)
    else:
        mask = 1.0

    x1 = tl.load(X + src, valid, 0.0)
    b1 = tl.load(B + off, valid, 0.0)
    scalar = x1 * b1
    if BWD:
        gs = tl.load(XS + i * H + h, valid, 0.0)
        ge = tl.load(XE + e * H + h, valid, 0.0)
        g = ge + mask * gs
        tl.atomic_add(DX + src, g * b1, valid, sem="relaxed")
        tl.store(DB + off, g * x1, valid)
        if MASK:
            gm = gs * scalar
    else:
        tl.store(XE + e * H + h, scalar, valid)
        tl.atomic_add(XS + i * H + h, scalar * mask, valid, sem="relaxed")

    x2 = tl.load(X + src + H, valid, 0.0)
    x3 = tl.load(X + src + 2 * H, valid, 0.0)
    b2 = tl.load(B + off + H, valid, 0.0)
    b3 = tl.load(B + off + 2 * H, valid, 0.0)
    a = (x2 * b2) * S3
    b = x3 * b3
    if BWD:
        da = tl.full((BLOCK,), 0.0, tl.float32)
        db = tl.full((BLOCK,), 0.0, tl.float32)
    for d in tl.static_range(3):
        v = tl.load(V + src + d * H, valid, 0.0)
        r = tl.load(R + 3 * e + d)
        if BWD:
            gv = tl.load(VS + dst + d * H, valid, 0.0)
            t = (gv * mask) * SH
            tl.atomic_add(DV + src + d * H, t * a, valid, sem="relaxed")
            da += t * v
            db += t * r
            tl.store(DR + 3 * e + d, tl.sum(t * b, 0))
            if MASK:
                gm += (gv * (v * a + r * b)) * SH
        else:
            y = ((v * a + r * b) * SH) * mask
            tl.atomic_add(VS + dst + d * H, y, valid, sem="relaxed")
    if BWD:
        tl.atomic_add(DX + src + H, (da * b2) * S3, valid, sem="relaxed")
        tl.atomic_add(DX + src + 2 * H, db * b3, valid, sem="relaxed")
        tl.store(DB + off + H, (da * x2) * S3, valid)
        tl.store(DB + off + 2 * H, db * x3, valid)
        if MASK:
            tl.store(DM + e, tl.sum(gm, 0))


def _launch(saved, outputs, grads=None):
    x, v, b, r, i, j, mask = saved
    e, h = b.size(0), v.size(2)
    if not e:
        return
    # Compile out mask loads/stores in the common hard-cutoff branch.
    m = mask if mask is not None else r
    dx, dv, db, dr, dm = grads if grads is not None else (x, v, b, r, m)
    _messages[(e,)](
        x,
        v,
        b,
        r,
        i,
        j,
        m,
        *outputs,
        dx,
        dv,
        db,
        dr,
        dm if dm is not None else r,
        h,
        1.0 / math.sqrt(3.0),
        1.0 / math.sqrt(h),
        mask is not None,
        grads is not None,
        triton.next_power_of_2(h),
        num_warps=4 if h > 128 else 2,
    )


class _EdgeMessages(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, vec, b, r, i, j, mask):
        saved = x, vec, b, r, i, j, mask
        ctx.save_for_backward(*saved)
        n, _, h = vec.shape
        outputs = (b.new_empty((b.size(0), h)), x.new_zeros((n, h)), torch.zeros_like(vec))
        _launch(saved, outputs)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, ge, gs, gv):
        saved = ctx.saved_tensors
        x, vec, b, r, _, _, mask = saved
        # Each edge writes all 3H entries of db. The node buffers alone
        # require zero-initialization for reductions over source atoms.
        dx, dv = torch.zeros_like(x), torch.zeros_like(vec)
        db, dr = torch.empty_like(b), torch.empty_like(r)
        dm = torch.empty_like(mask) if mask is not None else None
        _launch(saved, (ge.contiguous(), gs.contiguous(), gv.contiguous()), (dx, dv, db, dr, dm))
        return dx, dv, db, dr, None, None, dm


def phase_aggregate(layer, xh, vec, rbfh, direction, edges, mask=None):
    """Sum scalar, phase and vector messages on target nodes, in that order of work.

    edges[0] are source indices and edges[1] are targets. mask, when supplied,
    contains one differentiable scalar per edge. Returns phase channels first.
    """
    if layer.training or layer.reduce_mode != "sum" or torch.is_autocast_enabled():
        raise ValueError("Expected eval, sum aggregation, and autocast disabled")
    n, h, e = xh.size(0), layer.hidden_channels, rbfh.size(0)
    if (
        xh.shape != (n, 3 * h)
        or vec.shape != (n, 3, h)
        or rbfh.shape != (e, 3 * h)
        or direction.shape != (e, 3)
        or edges.shape != (2, e)
        or edges.device != xh.device
        or edges.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid edge or node tensors for the message kernel")
    xs = (xh, vec, rbfh, direction) if mask is None else (xh, vec, rbfh, direction, mask)
    if not xh.is_cuda or any(t.dtype != torch.float32 or t.device != xh.device for t in xs):
        raise ValueError("Expected CUDA FP32 tensors on a single device")
    if mask is not None and mask.numel() != e:
        raise ValueError("Expected one mask value per edge")
    source, target = edges
    m = mask.reshape(-1).contiguous() if mask is not None else None
    xe, summed, dv = _EdgeMessages.apply(
        xh.contiguous(),
        vec.contiguous(),
        rbfh.contiguous(),
        direction.contiguous(),
        target.contiguous(),
        source.contiguous(),
        m,
    )
    phase = layer._scalar_message(xe, rbfh)
    if m is not None:
        phase = phase * m[:, None]
    node_phase = phase.new_zeros((n, phase.size(1))).index_add_(0, target, phase)
    return torch.cat((node_phase, summed), -1), dv
