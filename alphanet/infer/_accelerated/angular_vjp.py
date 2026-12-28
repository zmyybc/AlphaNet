"""Experimental shorter angular VJP for the frozen packed AlphaNet projection.

A complete forward remains unchanged. Each projection's final derivative
has 352 angular and 32 radial outputs. Preserve all three FP16 products on
the radial path. For angular columns optionally omit the low half of the
weight (w), the incoming derivative (a), or both (h). A full-product
control (f) is also available. Suffixes such as -23 select layers.

This is approximate reverse arithmetic, never a default. Even with exact
site energies, changed forces may affect long-time behavior.
"""

import torch
import triton
import triton.language as tl


def parse(name):
    tag, sep, idx = name.partition("-")
    if tag not in ("adj71f", "adj71w", "adj71h", "adj71a", "adj71ws", "adj71hs", "adj71fs"):
        raise ValueError("Choose one of adj71f, adj71w, adj71a, adj71h and supported strip variants")
    if sep and (not idx or len(set(idx)) != len(idx) or any(k not in "0123" for k in idx)):
        raise ValueError("Choose layers from 0..3")
    return tag[5:], idx if sep else "0123"


@triton.jit
def _block(
    H,
    W,
    L,
    Parent,
    Carry,
    Out,
    M,
    Rows,
    row,
    col,
    BM: tl.constexpr,
    BN: tl.constexpr,
    KIND: tl.constexpr,
    TAIL: tl.constexpr,
    WIDE: tl.constexpr,
    ADD: tl.constexpr,
):
    m = row * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    n = col + tl.arange(0, BN)
    scale = tl.load(Parent + m, m < M, 1.0) * 0.125
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # 16 full K panels. Only the last 16 entries need a short panel.
    for start in range(0, 16):
        k = 32 * start + tl.arange(0, 32)
        p = m[:, None] * 1056 + k[None, :]
        b = k[:, None] + n[None, :] * 528
        ah = tl.load(H + p, m[:, None] < M, 0.0)
        wh = tl.load(W + b)
        if KIND != 3 or TAIL:
            if KIND != 2 or TAIL:
                ar = tl.load(H + p + 528, m[:, None] < M, 0.0)
                part = tl.dot(ar, wh)
                if KIND == 2 or KIND == 3:
                    part = tl.where(n[None, :] >= 352, part, 0.0)
            else:
                part = tl.full((BM, BN), 0.0, tl.float32)
            if KIND != 1 or TAIL:
                wr = tl.load(L + b)
                if KIND == 1 or KIND == 3:
                    wr = tl.where(n[None, :] >= 352, wr, 0.0).to(tl.float16)
                part = tl.dot(ah, wr, part)
            acc += tl.dot(ah, wh, part)
        else:
            acc += tl.dot(ah, wh)
    k2 = 512 + tl.arange(0, 16)
    p2 = m[:, None] * 1056 + k2[None, :]
    b2 = k2[:, None] + n[None, :] * 528
    ah2 = tl.load(H + p2, m[:, None] < M, 0.0)
    wh2 = tl.load(W + b2)
    if KIND != 3 or TAIL:
        if KIND != 2 or TAIL:
            ar2 = tl.load(H + p2 + 528, m[:, None] < M, 0.0)
            part2 = tl.dot(ar2, wh2)
            if KIND == 2 or KIND == 3:
                part2 = tl.where(n[None, :] >= 352, part2, 0.0)
        else:
            part2 = tl.full((BM, BN), 0.0, tl.float32)
        if KIND != 1 or TAIL:
            wr2 = tl.load(L + b2)
            if KIND == 1 or KIND == 3:
                wr2 = tl.where(n[None, :] >= 352, wr2, 0.0).to(tl.float16)
            part2 = tl.dot(ah2, wr2, part2)
        acc += tl.dot(ah2, wh2, part2)
    else:
        acc += tl.dot(ah2, wh2)
    out = acc * ((1.0 / 1024.0) / scale[:, None])
    dst = m[:, None] * 384 + n[None, :]
    if ADD:
        out += tl.load(Carry + dst, m[:, None] < Rows, 0.0)
    tl.store(Out + dst, out, m[:, None] < M)


@triton.jit(do_not_specialize=["M", "Rows"])
def _run71(
    H,
    W,
    L,
    Parent,
    Carry,
    Out,
    M,
    Rows,
    BM: tl.constexpr,
    BN: tl.constexpr,
    KIND: tl.constexpr,
    WIDE: tl.constexpr,
    ADD: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // (384 // BN)
    col = pid % (384 // BN) * BN
    if KIND == 0:
        _block(H, W, L, Parent, Carry, Out, M, Rows, row, col, BM, BN, 0, False, WIDE, ADD)
    else:
        if col + BN > 352:
            _block(H, W, L, Parent, Carry, Out, M, Rows, row, col, BM, BN, KIND, True, WIDE, ADD)
        else:
            _block(H, W, L, Parent, Carry, Out, M, Rows, row, col, BM, BN, KIND, False, WIDE, ADD)


def vjp(h, hi, lo, parent, carry, flag):
    m = len(h)
    if (
        not flag
        or flag[0] not in "fwah"
        or flag[1:] not in ("", "s")
        or h.shape != (m, 1056)
        or hi.shape != (384, 528)
        or hi.shape != lo.shape
        or any(
            x.dtype != torch.float16 or not x.is_contiguous() or x.device != h.device
            for x in (h, hi, lo)
        )
    ):
        raise ValueError("Expected contiguous paired FP16 planes")
    y = h.new_empty((m, 384), dtype=torch.float32)
    if not m:
        return y
    if (
        parent.shape != (1, m)
        or not parent.is_contiguous()
        or parent.dtype != torch.float32
        or parent.device != h.device
    ):
        raise ValueError("Use pair59b or pair59c scales")
    if carry is not None and (
        carry.shape[1:] != (384,)
        or len(carry) > m
        or carry.device != h.device
        or carry.dtype != torch.float32
    ):
        raise ValueError("Inconsistent descriptor gradient")
    add = carry is not None and len(carry) > 0
    bm, bn = (128, 64) if flag[1:] else (64, 128)
    kind = "fwah".index(flag[0])
    _run71[(triton.cdiv(m, bm) * (384 // bn),)](
        h,
        hi,
        lo,
        parent,
        carry.contiguous() if add else y,
        y,
        m,
        len(carry) if add else 0,
        bm,
        bn,
        kind,
        m * 1056 >= 2**31,
        add,
        num_warps=4,
        num_stages=3,
    )
    return y
