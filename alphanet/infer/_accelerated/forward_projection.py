"""Frozen AlphaNet forward for joint13.Transpose, hard cutoff and 176 channels.

Compute the radial gate and aggregate its messages in a single pass. The
diagonal projection still consumes the materialized gate. Message generation
uses the same values directly in registers instead of reading the gate back.
"""

import math

import torch
import triton
import triton.language as tl

from alphanet.infer._accelerated.gate_cache import encode60
from alphanet.infer._accelerated.vjp_storage import store51

# Channels per program, warps per program. Always group four adjacent edges.
_VARIANTS = ((32, 1), (64, 1), (64, 2), (16, 1))


@triton.jit(do_not_specialize=["E"])
def _forward(
    X,
    V,
    R,
    D,
    U,
    I,
    J,
    W,
    B,
    GATE,
    XE,
    XS,
    VS,
    CACHE,
    BASE,
    GRID,
    E,
    H: tl.constexpr,
    S3: tl.constexpr,
    SH: tl.constexpr,
    WIDE: tl.constexpr,
    BH: tl.constexpr,
    BITS: tl.constexpr = 0,
    EPS=None,
):
    start = tl.program_id(0) * 4
    e = start + tl.arange(0, 4)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    valid = e < E
    ok = valid[:, None] & (h[None, :] < H)
    # A partial final group contributes zeros to the first receiver.
    first = tl.load(I + start)
    i = tl.load(I + e, valid, first)
    j = tl.load(J + e, valid, 0)
    mixed = tl.max((i != first).to(tl.int32), 0)
    if WIDE:
        e = e.to(tl.int64)
        i = i.to(tl.int64)
        j = j.to(tl.int64)
        first = first.to(tl.int64)
    else:
        i = i.to(tl.int32)
        j = j.to(tl.int32)
        first = first.to(tl.int32)

    # R is shared among the three gate sections. Match the FP32 FMA order
    # of radial_gate._gate and joint13._transpose, adding bias only at the end.
    g0 = tl.full((4, BH), 0.0, tl.float32)
    g1 = tl.full((4, BH), 0.0, tl.float32)
    g2 = tl.full((4, BH), 0.0, tl.float32)
    for k in tl.static_range(8):
        r = tl.load(R + 8 * e + k, valid, 0.0)
        w0 = tl.load(W + k * (3 * H) + h, h < H, 0.0)
        w1 = tl.load(W + k * (3 * H) + H + h, h < H, 0.0)
        w2 = tl.load(W + k * (3 * H) + 2 * H + h, h < H, 0.0)
        g0 = tl.fma(r[:, None], w0[None, :], g0)
        g1 = tl.fma(r[:, None], w1[None, :], g1)
        g2 = tl.fma(r[:, None], w2[None, :], g2)

    off = e[:, None] * (3 * H) + h[None, :]
    src = j[:, None] * (3 * H) + h[None, :]
    d0 = tl.load(D + off, ok, 0.0)
    if BITS >= 16 and BITS <= 18:
        encode60(d0, CACHE, BASE, GRID, EPS, off, e, h, ok, valid, 0, BITS)
    elif BITS:
        store51(d0, CACHE, BASE, off, e, ok, valid, 0, BH, BITS)
    elif CACHE is not None:
        base = tl.load(GRID + e, valid, 0)[:, None] * (3 * H) + h[None, :]
        tl.store(CACHE + off, d0 - tl.load(BASE + base, ok, 0.0), ok)
    g0 = d0 * (g0 + tl.load(B + h, h < H, 0.0)[None, :])
    if GATE is not None:
        tl.store(GATE + off, g0, ok)
    x = tl.load(X + src, ok, 0.0) * g0
    tl.store(XE + e[:, None] * H + h[None, :], x, ok)
    d1 = tl.load(D + off + H, ok, 0.0)
    if BITS >= 16 and BITS <= 18:
        encode60(d1, CACHE, BASE, GRID, EPS, off + H, e, h, ok, valid, 1, BITS)
    elif BITS:
        store51(d1, CACHE, BASE, off + H, e, ok, valid, 1, BH, BITS)
    elif CACHE is not None:
        tl.store(CACHE + off + H, d1 - tl.load(BASE + base + H, ok, 0.0), ok)
    g1 = d1 * (g1 + tl.load(B + H + h, h < H, 0.0)[None, :])
    if GATE is not None:
        tl.store(GATE + off + H, g1, ok)
    a = (tl.load(X + src + H, ok, 0.0) * g1) * S3
    d2 = tl.load(D + off + 2 * H, ok, 0.0)
    if BITS >= 16 and BITS <= 18:
        encode60(d2, CACHE, BASE, GRID, EPS, off + 2 * H, e, h, ok, valid, 2, BITS)
    elif BITS:
        store51(d2, CACHE, BASE, off + 2 * H, e, ok, valid, 2, BH, BITS)
    elif CACHE is not None:
        tl.store(CACHE + off + 2 * H, d2 - tl.load(BASE + base + 2 * H, ok, 0.0), ok)
    g2 = d2 * (g2 + tl.load(B + 2 * H + h, h < H, 0.0)[None, :])
    if GATE is not None:
        tl.store(GATE + off + 2 * H, g2, ok)
    b = tl.load(X + src + 2 * H, ok, 0.0) * g2

    u0 = tl.load(U + 3 * e, valid, 0.0)
    u1 = tl.load(U + 3 * e + 1, valid, 0.0)
    u2 = tl.load(U + 3 * e + 2, valid, 0.0)
    y0 = (tl.load(V + src, ok, 0.0) * a + u0[:, None] * b) * SH
    y1 = (tl.load(V + src + H, ok, 0.0) * a + u1[:, None] * b) * SH
    y2 = (tl.load(V + src + 2 * H, ok, 0.0) * a + u2[:, None] * b) * SH
    if mixed == 0:
        dst = first * (3 * H) + h
        tl.atomic_add(XS + first * H + h, tl.sum(x, 0), h < H, sem="relaxed")
        tl.atomic_add(VS + dst, tl.sum(y0, 0), h < H, sem="relaxed")
        tl.atomic_add(VS + dst + H, tl.sum(y1, 0), h < H, sem="relaxed")
        tl.atomic_add(VS + dst + 2 * H, tl.sum(y2, 0), h < H, sem="relaxed")
    else:
        # Runs can end mid-group, or the graph may be completely unsorted.
        dst_all = i[:, None] * (3 * H) + h[None, :]
        tl.atomic_add(XS + i[:, None] * H + h[None, :], x, ok, sem="relaxed")
        tl.atomic_add(VS + dst_all, y0, ok, sem="relaxed")
        tl.atomic_add(VS + dst_all + H, y1, ok, sem="relaxed")
        tl.atomic_add(VS + dst_all + 2 * H, y2, ok, sem="relaxed")


def forward(
    x,
    v,
    r,
    d,
    u,
    i,
    j,
    w,
    b,
    variant=0,
    cache=None,
    base=None,
    bins=None,
    write_gate=True,
    bits=0,
    scales=None,
):
    """For contiguous CUDA inputs validated by joint4, i=target and j=source.

    Returns gate, scalar edge messages, scalar node sums, vector node sums.
    The caller handles context saving, diagonal projection and the VJP.
    """
    n, _, h = v.shape
    e = d.size(0)
    if h != 176 or not 0 <= variant < len(_VARIANTS):
        raise ValueError("Expected AlphaNet width 176 and front14 variant 0..3")
    bh, warps = _VARIANTS[variant]
    gate = torch.empty_like(d) if write_gate else None
    xe = x.new_empty((e, h))
    summed = x.new_zeros((n, h))
    dv = torch.zeros_like(v)
    if e:
        grid = (triton.cdiv(e, 4), triton.cdiv(h, bh))
        _forward[grid](
            x,
            v,
            r,
            d,
            u,
            i,
            j,
            w,
            b,
            gate,
            xe,
            summed,
            dv,
            cache,
            base,
            bins,
            e,
            h,
            1.0 / math.sqrt(3.0),
            1.0 / math.sqrt(h),
            max(e, n) * (3 * h) >= 2**31,
            bh,
            bits,
            scales,
            num_warps=warps,
        )
    return gate, xe, summed, dv
