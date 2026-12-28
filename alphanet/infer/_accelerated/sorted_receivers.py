"""Receiver-owned forward sums on direct AlphaNet cones.

Each program writes its complete receiver/channel tile once. Work is
proportional to its actual degree, including empty, short and long lists.
Scalar embedding, vector embedding, frame mean, projected messages and phase
can share a single pointer array. Reverse-mode scatters are unchanged.
The operator fixes the forward reduction tree for a given edge order.
It does not guarantee reproducible forces or identical neighbor order.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.embedding import _radial

# (edges per iteration, channel strip, warps, double reduction, use front, use scalar)
SCHEDULES = {
    "a": (8, 32, 1, False, False, False),
    "b": (8, 32, 1, False, True, False),
    "c": (8, 32, 1, False, True, True),
    "d": (16, 32, 2, False, True, True),
    "e": (8, 64, 2, False, True, True),
    "f": (8, 32, 2, True, True, True),
    "g": (32, 16, 4, False, True, True),
    "h": (4, 64, 1, False, True, True),
}

active = ContextVar("ordered67", default=None)


@contextmanager
def expose(ptr, plan):
    token = active.set((ptr, plan))
    try:
        yield
    finally:
        active.reset(token)


def sorted_rows(edges, r, n, sorted_receivers=False):
    if max(n, len(r)) >= 2**31 or edges.shape != (2, len(r)) or not edges.is_contiguous():
        raise ValueError("Expected a contiguous int32-addressable cone")
    # Preserve each receiver's original edge order. The global GPU domain
    # builder already emits complete incoming lists in receiver order.
    if not sorted_receivers:
        order = edges[1].argsort(stable=True)
        edges = edges.index_select(1, order)
        r = r.index_select(0, order)
    keys = torch.arange(n + 1, device=edges.device, dtype=edges.dtype)
    p = torch.searchsorted(edges[1], keys, out_int32=True)
    return edges, r, p


@triton.jit
def _fold(a, DOUBLE: tl.constexpr):
    if DOUBLE:
        return a.to(tl.float64)
    else:
        return a


@triton.jit
def _scalar(
    X,
    Ptr,
    Y,
    E,
    D: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    DOUBLE: tl.constexpr,
    MEAN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.minimum(tl.load(Ptr + row), E)
    stop = tl.minimum(tl.load(Ptr + row + 1), E)
    t = tl.arange(0, T)
    h = tl.arange(0, H)
    total = _fold(tl.full((T, H), 0.0, tl.float32), DOUBLE)
    for k in range(start, stop, T):
        e = k + t
        values = tl.load(
            X + e[:, None].to(tl.int64) * D + h[None, :], (e[:, None] < stop) & (h[None, :] < D), 0.0
        )
        total += _fold(values, DOUBLE)
    summed = tl.sum(total, axis=0)
    if MEAN:
        summed = summed / tl.maximum(1, stop - start)
    tl.store(Y + row * D + h, summed, h < D)


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, i, ptr, n, mean, double):
        m, d = x.shape
        if (
            x.dtype != torch.float32
            or not x.is_contiguous()
            or i.shape != (m,)
            or n + 1 > len(ptr)
            or not 0 < d <= 176
        ):
            raise ValueError("Invalid direct scalar or frame sum")
        ctx.save_for_backward(i, ptr)
        ctx.n, ctx.mean = n, mean
        y = x.new_empty(n, d)
        if n:
            t = 32 if d == 3 else 16
            _scalar[(n,)](
                x,
                ptr,
                y,
                m,
                d,
                t,
                triton.next_power_of_2(d),
                double,
                mean,
                num_warps=1 if d == 3 else 4,
            )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        i, ptr = ctx.saved_tensors
        if ctx.mean:
            c = ptr[: ctx.n + 1].clamp_max(len(i))
            count = (c[1:] - c[:-1]).clamp_min_(1)
            g = g / count[:, None]
        return g.index_select(0, i), None, None, None, None, None


def reduce(x, i, ptr, n, mean, plan):
    return _Sum.apply(x.contiguous(), i, ptr, n, mean, plan[3])


@triton.jit
def _embed(
    X,
    R,
    U,
    J,
    Ptr,
    Table,
    Y,
    STEP: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    BH: tl.constexpr,
    DOUBLE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    start = tl.load(Ptr + row)
    stop = tl.load(Ptr + row + 1)
    t = tl.arange(0, T)
    acc0 = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
    if D == 3:
        acc1 = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
        acc2 = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
    for k in range(start, stop, T):
        e = (k + t).to(tl.int64)
        ok = e < stop
        mask = ok[:, None] & (h[None, :] < 176)
        j = tl.load(J + e, ok, 0).to(tl.int64)
        x = tl.load(R + e, ok, 0.0) * STEP
        value, _ = _radial(Table, x[:, None], h[None, :], mask, STEP, True, False)
        source = tl.load(X + j[:, None] * 176 + h[None, :], mask, 0.0)
        if D == 3:
            u0 = tl.load(U + e * 3, ok, 0.0)
            u1 = tl.load(U + e * 3 + 1, ok, 0.0)
            u2 = tl.load(U + e * 3 + 2, ok, 0.0)
            acc0 += _fold((value * u0[:, None]) * source, DOUBLE)
            acc1 += _fold((value * u1[:, None]) * source, DOUBLE)
            acc2 += _fold((value * u2[:, None]) * source, DOUBLE)
        else:
            acc0 += _fold(value * source, DOUBLE)
    off = row * (176 * D) + h
    tl.store(Y + off, tl.sum(acc0, 0), h < 176)
    if D == 3:
        tl.store(Y + off + 176, tl.sum(acc1, 0), h < 176)
        tl.store(Y + off + 352, tl.sum(acc2, 0), h < 176)


def embed(x, r, u, j, info, table, out, step, dim):
    ptr, plan = info
    t, bh, warps, double, _, _ = plan
    if len(out) + 1 > len(ptr):
        raise ValueError("Incomplete receiver pointer array")
    if len(out):
        _embed[(len(out), triton.cdiv(176, bh))](
            x,
            r,
            r if u is None else u,
            j,
            ptr,
            table,
            out,
            step,
            dim,
            t,
            bh,
            double,
            num_warps=warps,
            num_stages=1,
        )


@triton.jit
def _messages(
    X,
    V,
    R,
    D,
    U,
    J,
    Ptr,
    W,
    B,
    GATE,
    XE,
    XS,
    VS,
    E,
    S3: tl.constexpr,
    SH: tl.constexpr,
    T: tl.constexpr,
    BH: tl.constexpr,
    DOUBLE: tl.constexpr,
    ZERO: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.minimum(tl.load(Ptr + row), E)
    stop = tl.minimum(tl.load(Ptr + row + 1), E)
    t = tl.arange(0, T)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    scalar = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
    v0 = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
    v1 = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
    v2 = _fold(tl.full((T, BH), 0.0, tl.float32), DOUBLE)
    for k in range(start, stop, T):
        e = (k + t).to(tl.int64)
        valid = e < stop
        ok = valid[:, None] & (h[None, :] < 176)
        j = tl.load(J + e, valid, 0).to(tl.int64)
        src = j[:, None] * 528 + h[None, :]
        pos = e[:, None] * 528 + h[None, :]
        g0 = tl.full((T, BH), 0.0, tl.float32)
        g1 = tl.full((T, BH), 0.0, tl.float32)
        g2 = tl.full((T, BH), 0.0, tl.float32)
        for z in tl.static_range(8):
            r = tl.load(R + e * 8 + z, valid, 0.0)
            w0 = tl.load(W + z * 528 + h, h < 176, 0.0)
            w1 = tl.load(W + z * 528 + h + 176, h < 176, 0.0)
            w2 = tl.load(W + z * 528 + h + 352, h < 176, 0.0)
            g0 = tl.fma(r[:, None], w0[None, :], g0)
            g1 = tl.fma(r[:, None], w1[None, :], g1)
            g2 = tl.fma(r[:, None], w2[None, :], g2)
        g0 = tl.load(D + pos, ok, 0.0) * (g0 + tl.load(B + h, h < 176, 0.0)[None, :])
        g1 = tl.load(D + pos + 176, ok, 0.0) * (g1 + tl.load(B + h + 176, h < 176, 0.0)[None, :])
        g2 = tl.load(D + pos + 352, ok, 0.0) * (g2 + tl.load(B + h + 352, h < 176, 0.0)[None, :])
        if GATE is not None:
            tl.store(GATE + pos, g0, ok)
            tl.store(GATE + pos + 176, g1, ok)
            tl.store(GATE + pos + 352, g2, ok)
        xe = tl.load(X + src, ok, 0.0) * g0
        tl.store(XE + e[:, None] * 176 + h[None, :], xe, ok)
        scalar += _fold(xe, DOUBLE)
        if ZERO:
            x0 = tl.full((T, BH), 0.0, tl.float32)
            x1 = tl.full((T, BH), 0.0, tl.float32)
            x2 = tl.full((T, BH), 0.0, tl.float32)
        else:
            a = (tl.load(X + src + 176, ok, 0.0) * g1) * S3
            x0 = tl.load(V + src, ok, 0.0) * a
            x1 = tl.load(V + src + 176, ok, 0.0) * a
            x2 = tl.load(V + src + 352, ok, 0.0) * a
        b = tl.load(X + src + 352, ok, 0.0) * g2
        u0 = tl.load(U + 3 * e, valid, 0.0)
        u1 = tl.load(U + 3 * e + 1, valid, 0.0)
        u2 = tl.load(U + 3 * e + 2, valid, 0.0)
        v0 += _fold((x0 + u0[:, None] * b) * SH, DOUBLE)
        v1 += _fold((x1 + u1[:, None] * b) * SH, DOUBLE)
        v2 += _fold((x2 + u2[:, None] * b) * SH, DOUBLE)
    tl.store(XS + row * 176 + h, tl.sum(scalar, axis=0), h < 176)
    tl.store(VS + row * 528 + h, tl.sum(v0, axis=0), h < 176)
    tl.store(VS + row * 528 + h + 176, tl.sum(v1, axis=0), h < 176)
    tl.store(VS + row * 528 + h + 352, tl.sum(v2, axis=0), h < 176)


def messages(x, v, r, d, u, j, w, b, info, zero, write_gate=True):
    ptr, plan = info
    t, bh, warps, double, _, _ = plan
    n = len(x)
    if n + 1 > len(ptr) or len(v) != n:
        raise ValueError("Missing receiver pointers for the message prefix")
    gate = torch.empty_like(d) if write_gate else None
    xe = x.new_empty(len(d), 176)
    xs = x.new_empty(n, 176)
    vs = torch.empty_like(v)
    if n:
        _messages[(n, triton.cdiv(176, bh))](
            x,
            v,
            r,
            d,
            u,
            j,
            ptr,
            w,
            b,
            gate,
            xe,
            xs,
            vs,
            len(d),
            1.0 / math.sqrt(3.0),
            1.0 / math.sqrt(176.0),
            t,
            bh,
            double,
            zero,
            num_warps=warps,
            num_stages=1,
        )
    return gate, xe, xs, vs
