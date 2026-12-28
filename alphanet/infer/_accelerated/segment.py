"""Blockwise receiver reduction for frozen AlphaNet edge messages.

Kokkos emits runs of adjacent edges with a common receiver. For each short
block, inspect every receiver on device. A uniform block emits one update per
channel. Mixed blocks use the scatter path, including arbitrary permutations
and tiles cutting a run in half. No topology or node mapping survives a call.
"""

import math

import torch
import triton
import triton.language as tl

from alphanet.infer._accelerated.phase_aggregate import _EdgeMessages

# Only change these before capturing a graph. Four edges align with the common
# 28-neighbor Si case. Keep each program warp-local for the row reductions.
_BE, _BH, _NW = 4, 64, 1


@triton.jit(do_not_specialize=["E"])
def _reduce(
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
    E,
    H: tl.constexpr,
    S3: tl.constexpr,
    SH: tl.constexpr,
    MASK: tl.constexpr,
    WIDE: tl.constexpr,
    BE: tl.constexpr,
    BH: tl.constexpr,
):
    start = tl.program_id(0) * BE
    e = start + tl.arange(0, BE)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    ok = (e[:, None] < E) & (h[None, :] < H)
    # Padded lanes adopt the first receiver, with all contributions zero.
    first = tl.load(I + start)
    i = tl.load(I + e, e < E, first)
    j = tl.load(J + e, e < E, 0)
    mixed = tl.max((i != first).to(tl.int32), axis=0)
    if WIDE:
        e = e.to(tl.int64)
        i = i.to(tl.int64)
        j = j.to(tl.int64)
        first = first.to(tl.int64)
    else:
        i = i.to(tl.int32)
        j = j.to(tl.int32)
        first = first.to(tl.int32)

    src = j[:, None] * (3 * H) + h[None, :]
    off = e[:, None] * (3 * H) + h[None, :]
    x = tl.load(X + src, ok, 0.0) * tl.load(B + off, ok, 0.0)
    a = (tl.load(X + src + H, ok, 0.0) * tl.load(B + off + H, ok, 0.0)) * S3
    b = tl.load(X + src + 2 * H, ok, 0.0) * tl.load(B + off + 2 * H, ok, 0.0)
    tl.store(XE + e[:, None] * H + h[None, :], x, ok)
    if MASK:
        weight = tl.load(M + e, e < E, 0.0)
        x = x * weight[:, None]

    v0 = tl.load(V + src, ok, 0.0)
    v1 = tl.load(V + src + H, ok, 0.0)
    v2 = tl.load(V + src + 2 * H, ok, 0.0)
    r0 = tl.load(R + e * 3, e < E, 0.0)
    r1 = tl.load(R + e * 3 + 1, e < E, 0.0)
    r2 = tl.load(R + e * 3 + 2, e < E, 0.0)
    y0 = (v0 * a + r0[:, None] * b) * SH
    y1 = (v1 * a + r1[:, None] * b) * SH
    y2 = (v2 * a + r2[:, None] * b) * SH
    if MASK:
        y0 = y0 * weight[:, None]
        y1 = y1 * weight[:, None]
        y2 = y2 * weight[:, None]
    if mixed == 0:
        dst = first * (3 * H) + h
        tl.atomic_add(XS + first * H + h, tl.sum(x, 0), h < H, sem="relaxed")
        tl.atomic_add(VS + dst, tl.sum(y0, 0), h < H, sem="relaxed")
        tl.atomic_add(VS + dst + H, tl.sum(y1, 0), h < H, sem="relaxed")
        tl.atomic_add(VS + dst + 2 * H, tl.sum(y2, 0), h < H, sem="relaxed")
    else:
        fanout = i[:, None] * (3 * H) + h[None, :]
        tl.atomic_add(XS + i[:, None] * H + h[None, :], x, ok, sem="relaxed")
        tl.atomic_add(VS + fanout, y0, ok, sem="relaxed")
        tl.atomic_add(VS + fanout + H, y1, ok, sem="relaxed")
        tl.atomic_add(VS + fanout + 2 * H, y2, ok, sem="relaxed")


def forward_segment(x, vec, b, r, i, j, mask, out):
    n, _, h = vec.shape
    e = b.size(0)
    if e:
        grid = (triton.cdiv(e, _BE), triton.cdiv(h, _BH))
        _reduce[grid](
            x,
            vec,
            b,
            r,
            i,
            j,
            mask if mask is not None else r,
            *out,
            e,
            h,
            1.0 / math.sqrt(3.0),
            1.0 / math.sqrt(h),
            mask is not None,
            max(n, e) * (3 * h) >= 2**31,
            _BE,
            _BH,
            num_warps=_NW,
        )


class _SegmentMessages(_EdgeMessages):
    # Same three outputs and saved inputs as the per-edge kernel. Its backward
    # already gathers target adjoints and scatters to unrestricted senders.
    @staticmethod
    def forward(ctx, x, vec, b, r, i, j, mask):
        ctx.save_for_backward(x, vec, b, r, i, j, mask)
        n, _, h = vec.shape
        e = b.size(0)
        out = b.new_empty((e, h)), x.new_zeros((n, h)), torch.zeros_like(vec)
        forward_segment(x, vec, b, r, i, j, mask, out)
        return out


def segment_aggregate(layer, xh, vec, rbfh, direction, edges, mask=None):
    """Drop-in phase_aggregate with short receiver segments in the forward pass."""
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
        raise ValueError("Invalid edge or node tensors for receiver segments")
    xs = (xh, vec, rbfh, direction) if mask is None else (xh, vec, rbfh, direction, mask)
    if not xh.is_cuda or any(t.dtype != torch.float32 or t.device != xh.device for t in xs):
        raise ValueError("Expected CUDA FP32 tensors on a single device")
    if mask is not None and mask.numel() != e:
        raise ValueError("Expected one mask value per edge")
    source, target = edges
    m = mask.reshape(-1).contiguous() if mask is not None else None
    xe, summed, dv = _SegmentMessages.apply(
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
