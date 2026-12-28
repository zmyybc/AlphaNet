"""Frozen scalarization MLP with three local partials per edge end and channel.

The local coordinates p = frame.T @ S are per-channel scalars. Cache just
d(MLP(p0, p1**2, p2) + p0)/dp, reusing forward SiLU evaluations. The
resulting VJP needs no hidden activations, weight loads or sigmoid replay.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.ops.scalarization import fused_scalarization_mlp

# Forward tile sizes and warps. Only change before capturing a graph.
_BH, _BQ, _NW = 32, 16, 1


@triton.jit
def _values_jac(
    S,
    F,
    I,
    J,
    W,
    B,
    V,
    C,
    A,
    D,
    P,
    H: tl.constexpr,
    Q: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
    BQ: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    h = (block // 2) * BH + tl.arange(0, BH)
    side = block % 2
    valid = h < H
    idx = tl.where(side == 0, tl.load(I + e), tl.load(J + e)).to(tl.int64)
    s0 = tl.load(S + idx * (3 * H) + h, valid, 0.0)
    s1 = tl.load(S + idx * (3 * H) + H + h, valid, 0.0)
    s2 = tl.load(S + idx * (3 * H) + 2 * H + h, valid, 0.0)
    f = F + 9 * e
    p0 = tl.load(f) * s0 + tl.load(f + 3) * s1 + tl.load(f + 6) * s2
    p1 = tl.load(f + 1) * s0 + tl.load(f + 4) * s1 + tl.load(f + 7) * s2
    p2 = tl.load(f + 2) * s0 + tl.load(f + 5) * s1 + tl.load(f + 8) * s2
    sq = p1 * p1
    y = tl.full((BH,), 0.0, tl.float32)
    j0 = tl.full((BH,), 0.0, tl.float32)
    j1 = tl.full((BH,), 0.0, tl.float32)
    j2 = tl.full((BH,), 0.0, tl.float32)
    for base in tl.static_range(0, Q, BQ):
        q = base + tl.arange(0, BQ)
        a = tl.load(W + 3 * q, q < Q, 0.0)
        b = tl.load(W + 3 * q + 1, q < Q, 0.0)
        c = tl.load(W + 3 * q + 2, q < Q, 0.0)
        bias = tl.load(B + q, q < Q, 0.0)
        v = tl.load(V + q, q < Q, 0.0)
        z = (
            a[:, None] * p0[None, :]
            + b[:, None] * sq[None, :]
            + c[:, None] * p2[None, :]
            + bias[:, None]
        )
        sig = tl.sigmoid(z)
        vs = v[:, None] * sig
        y += tl.sum(v[:, None] * z * sig, 0)
        dz = vs * (1.0 + z * (1.0 - sig))
        j0 += tl.sum(a[:, None] * dz, 0)
        j1 += tl.sum(b[:, None] * dz, 0)
        j2 += tl.sum(c[:, None] * dz, 0)
    val = (y + tl.load(C) + p0) * SCALE
    tl.store(A + e * H + h, val, valid & (side == 0))
    tl.store(D + e * H + h, val, valid & (side == 1))
    off = e * (6 * H) + side * (3 * H) + h
    tl.store(P + off, j0 + 1.0, valid)
    tl.store(P + off + H, (2.0 * p1) * j1, valid)
    tl.store(P + off + 2 * H, j2, valid)


@triton.jit
def _vjp(S, F, I, J, P, GA, GD, DS, DF, H: tl.constexpr, SCALE: tl.constexpr, BH: tl.constexpr):
    # A program owns all channels of both ends, so df needs no atomics.
    e = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BH)
    valid = h < H
    f = F + 9 * e
    f0 = tl.load(f)
    f1 = tl.load(f + 1)
    f2 = tl.load(f + 2)
    f3 = tl.load(f + 3)
    f4 = tl.load(f + 4)
    f5 = tl.load(f + 5)
    f6 = tl.load(f + 6)
    f7 = tl.load(f + 7)
    f8 = tl.load(f + 8)
    for side in tl.static_range(2):
        if side == 0:
            idx = tl.load(I + e).to(tl.int64)
            g = tl.load(GA + e * H + h, valid, 0.0) * SCALE
        else:
            idx = tl.load(J + e).to(tl.int64)
            g = tl.load(GD + e * H + h, valid, 0.0) * SCALE
        off = e * (6 * H) + side * (3 * H) + h
        d0 = g * tl.load(P + off, valid, 0.0)
        d1 = g * tl.load(P + off + H, valid, 0.0)
        d2 = g * tl.load(P + off + 2 * H, valid, 0.0)
        pos = idx * (3 * H) + h
        s0 = tl.load(S + pos, valid, 0.0)
        s1 = tl.load(S + pos + H, valid, 0.0)
        s2 = tl.load(S + pos + 2 * H, valid, 0.0)
        tl.atomic_add(DS + pos, f0 * d0 + f1 * d1 + f2 * d2, valid, sem="relaxed")
        tl.atomic_add(DS + pos + H, f3 * d0 + f4 * d1 + f5 * d2, valid, sem="relaxed")
        tl.atomic_add(DS + pos + 2 * H, f6 * d0 + f7 * d1 + f8 * d2, valid, sem="relaxed")
        if side == 0:
            i0, i1, i2 = s0, s1, s2
            a0, a1, a2 = d0, d1, d2
        else:
            df = DF + 9 * e
            tl.store(df, tl.sum(i0 * a0 + s0 * d0, 0))
            tl.store(df + 1, tl.sum(i0 * a1 + s0 * d1, 0))
            tl.store(df + 2, tl.sum(i0 * a2 + s0 * d2, 0))
            tl.store(df + 3, tl.sum(i1 * a0 + s1 * d0, 0))
            tl.store(df + 4, tl.sum(i1 * a1 + s1 * d1, 0))
            tl.store(df + 5, tl.sum(i1 * a2 + s1 * d2, 0))
            tl.store(df + 6, tl.sum(i2 * a0 + s2 * d0, 0))
            tl.store(df + 7, tl.sum(i2 * a1 + s2 * d1, 0))
            tl.store(df + 8, tl.sum(i2 * a2 + s2 * d2, 0))


class _LocalMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, frame, i, j, w, b, v, c):
        e, h, q = frame.size(0), s.size(2), w.size(0)
        p = s.new_empty((e, 2, 3, h))
        a = s.new_empty((e, h))
        d = torch.empty_like(a)
        if e:
            _values_jac[(e, 2 * triton.cdiv(h, _BH))](
                s,
                frame,
                i,
                j,
                w,
                b,
                v,
                c,
                a,
                d,
                p,
                h,
                q,
                1.0 / math.sqrt(h),
                _BH,
                _BQ,
                num_warps=_NW,
                enable_fp_fusion=True,
            )
        ctx.save_for_backward(s, frame, i, j, p)
        return a, d

    @staticmethod
    @once_differentiable
    def backward(ctx, ga, gd):
        s, frame, i, j, p = ctx.saved_tensors
        ds, df = torch.zeros_like(s), torch.empty_like(frame)
        e, h = frame.size(0), s.size(2)
        if e:
            _vjp[(e,)](
                s,
                frame,
                i,
                j,
                p,
                ga.contiguous(),
                gd.contiguous(),
                ds,
                df,
                h,
                1.0 / math.sqrt(h),
                triton.next_power_of_2(h),
                num_warps=4 if h > 128 else 2,
                enable_fp_fusion=True,
            )
        return ds, df, None, None, None, None, None, None


def local_mlp(S, edge_frame, idx_i, idx_j, lin, hidden_channels):
    """Evaluate frozen FP32 scalar features. Only first geometry derivatives."""
    if not torch.is_grad_enabled() or not (S.requires_grad or edge_frame.requires_grad):
        return fused_scalarization_mlp(
            S, edge_frame, idx_i, idx_j, lin, hidden_channels, inference_only=True
        )
    if any(p.requires_grad for p in lin.parameters()) or not isinstance(lin[1], torch.nn.SiLU):
        raise ValueError("Local partials require a frozen Linear-SiLU-Linear MLP")
    w, b, v, c = lin[0].weight, lin[0].bias, lin[2].weight, lin[2].bias
    e, h = edge_frame.shape[0], hidden_channels
    if c is None:
        c = S.new_zeros(1)
    if (
        S.ndim != 3
        or S.shape[1:] != (3, h)
        or edge_frame.shape != (e, 3, 3)
        or w.size(1) != 3
        or v.shape != (1, w.size(0))
        or b is None
        or any(
            t.device != S.device or t.numel() != e or t.dtype not in (torch.int32, torch.int64)
            for t in (idx_i, idx_j)
        )
    ):
        raise ValueError("Invalid scalarization dimensions or edge indices")
    if not S.is_cuda or any(
        t.device != S.device or t.dtype != torch.float32 for t in (S, edge_frame, w, b, v, c)
    ):
        raise ValueError("Local partials require CUDA FP32 geometry and weights")
    return _LocalMLP.apply(
        S.contiguous(),
        edge_frame.contiguous(),
        idx_i.contiguous(),
        idx_j.contiguous(),
        w.contiguous(),
        b.contiguous(),
        v.contiguous(),
        c.contiguous(),
    )
