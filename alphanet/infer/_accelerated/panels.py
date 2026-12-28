"""Packed FP16x3 directional projections with exact 16-column tails.

With 528 channels there are 16 complete K=32 panels and one K=16
panel. Use a separate MMAv2 operation on the last 16 to remove the K masks
from the loop. For N=528, optionally compute the final 16 columns with a
neighboring full panel, reusing both halves of X. Other choices keep the
tail in its own program. All variants retain HH, HL and LH contributions.
Only the pair59c scaling and raw FP32 or tape34a slope storage are allowed.
"""

import torch
import triton
import triton.language as tl

# (output tail, backward-input row height, epilogues to replace)
# 0 = separate program, 1 = join one panel, 2 = separate joined launch
OPTIONS = {
    "a": (0, 64, (3, 1, 4, 5)),
    "b": (1, 64, (3, 1, 4, 5)),
    "c": (2, 64, (3, 1, 4, 5)),
    "d": (1, 128, (4,)),
    "e": (1, 64, (1, 4, 5)),
    "f": (0, 64, (1, 4, 5)),
    "g": (1, 64, (4,)),
}


@triton.jit
def _read73(X, m, k, s, valid, K: tl.constexpr, PLAIN: tl.constexpr):
    if PLAIN:
        # Only EP=4 starts with an FP32 adjoint.
        v = tl.load(X + m[:, None] * K + k[None, :], valid[:, None], 0.0) * s[:, None]
        a = v.to(tl.float16)
        r = (v - a.to(tl.float32)).to(tl.float16)
    else:
        p = m[:, None] * (K * 2) + k[None, :]
        a = tl.load(X + p, valid[:, None], 0.0)
        r = tl.load(X + p + K, valid[:, None], 0.0)
    return a, r


@triton.jit
def _product73(a, r, W, L, k, n, K: tl.constexpr):
    p = k[:, None] + n[None, :] * K
    w = tl.load(W + p)
    l = tl.load(L + p)
    value = tl.dot(r, w)
    value = tl.dot(a, l, value)
    return tl.dot(a, w, value)


@triton.jit
def _finish73(value, m, n, s, ok, B, Z, Y, Prefix, N: tl.constexpr, EP: tl.constexpr):
    scale = ((1.0 / 1024.0) / s)[:, None]
    y = value * scale
    out = m[:, None] * N + n[None, :]
    if EP == 1 or EP == 3:
        y += tl.load(B + n)[None, :]
    if EP == 3:
        sig = tl.sigmoid(y)
        if Z.dtype.element_ty == tl.int16:
            slope = sig * (1.0 + y * (1.0 - sig))
            code = tl.floor((slope - 0.5) * 54600.0 + 0.5)
            tl.store(Z + out, code.to(tl.int16), ok[:, None])
        else:
            tl.store(Z + out, y, ok[:, None])
        y = y * sig
    if EP == 4:
        z = tl.load(Z + out, ok[:, None], 0).to(tl.float32)
        if Z.dtype.element_ty == tl.int16:
            y *= z * (1.0 / 54600.0) + 0.5
        else:
            sig = tl.sigmoid(z)
            y = y * sig * (1.0 + z * (1.0 - sig))
    if EP == 5:
        y += tl.load(Z + out, m[:, None] < Prefix, 0.0)
    if EP == 3 or EP == 4:
        if EP == 3:
            mult = tl.minimum(s * 0.0625, 8192.0)
        else:
            mult = s * 0.125
        u = y * mult[:, None]
        hi = u.to(tl.float16)
        lo = (u - hi.to(tl.float32)).to(tl.float16)
        pos = m[:, None] * (N * 2) + n[None, :]
        tl.store(Y + pos, hi, ok[:, None])
        tl.store(Y + pos + N, lo, ok[:, None])
    else:
        tl.store(Y + out, y, ok[:, None])


@triton.jit
def _block73(
    X,
    W,
    L,
    B,
    Z,
    Y,
    S,
    M,
    Prefix,
    row,
    col,
    K: tl.constexpr,
    N: tl.constexpr,
    EP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WIDE: tl.constexpr,
    EXTRA: tl.constexpr,
):
    m = row * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    ok = m < M
    n = col + tl.arange(0, BN)
    s = tl.load(S + m, ok, 1.0)
    if EP == 1:
        s = tl.minimum(s * 0.0625, 8192.0)
    elif EP == 0 or EP == 5:
        s = s * 0.125
    acc = tl.full((BM, BN), 0.0, tl.float32)
    if EXTRA:
        tail = tl.full((BM, 16), 0.0, tl.float32)
        last = 512 + tl.arange(0, 16)
    for step in range(0, K // 32):
        k = step * 32 + tl.arange(0, 32)
        a, r = _read73(X, m, k, s, ok, K, EP == 4)
        acc += _product73(a, r, W, L, k, n, K)
        if EXTRA:
            tail += _product73(a, r, W, L, k, last, K)
    if K == 528:
        end = 512 + tl.arange(0, 16)
        ah, ar = _read73(X, m, end, s, ok, K, EP == 4)
        acc += _product73(ah, ar, W, L, end, n, K)
        if EXTRA:
            tail += _product73(ah, ar, W, L, end, last, K)
    _finish73(acc, m, n, s, ok, B, Z, Y, Prefix, N, EP)
    if EXTRA:
        _finish73(tail, m, last, s, ok, B, Z, Y, Prefix, N, EP)


@triton.jit(do_not_specialize=["M", "Prefix"])
def _launch73(
    X,
    W,
    L,
    B,
    Z,
    Y,
    S,
    M,
    Prefix,
    K: tl.constexpr,
    N: tl.constexpr,
    EP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    WIDE: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    if MODE == 3:
        _block73(X, W, L, B, Z, Y, S, M, Prefix, pid, 512 - BN, K, N, EP, BM, BN, WIDE, True)
    elif MODE == 4:
        _block73(X, W, L, B, Z, Y, S, M, Prefix, pid, 512, K, N, EP, BM, 16, WIDE, False)
    elif MODE == 1:
        row = pid // (512 // BN)
        group = pid % (512 // BN)
        if group == 512 // BN - 1:
            _block73(X, W, L, B, Z, Y, S, M, Prefix, row, 512 - BN, K, N, EP, BM, BN, WIDE, True)
        else:
            _block73(X, W, L, B, Z, Y, S, M, Prefix, row, group * BN, K, N, EP, BM, BN, WIDE, False)
    else:
        groups: tl.constexpr = N // BN - 1 if MODE == 2 else N // BN
        row = pid // groups
        col = pid % groups * BN
        _block73(X, W, L, B, Z, Y, S, M, Prefix, row, col, K, N, EP, BM, BN, WIDE, False)


def run(x, w, b, z, ep, scales, choice):
    kind, bwd, ops = OPTIONS[choice]
    hi, lo = w
    m = len(x)
    n, k = hi.shape
    if (
        ep not in (0, 1, 3, 4, 5)
        or (n, k) != ((528, 384) if ep == 3 else (384, 528) if ep in (0, 5) else (528, 528))
        or hi.dtype != torch.float16
        or lo.shape != hi.shape
        or lo.dtype != hi.dtype
        or scales.numel() < m
        or scales.dtype != torch.float32
        or x.shape != (m, k if ep == 4 else k * 2)
        or x.dtype != (torch.float32 if ep == 4 else torch.float16)
        or (ep in (3, 4) and (z.shape != (m, 528) or z.dtype not in (torch.int16, torch.float32)))
        or (ep == 5 and (z.shape[1:] != (384,) or len(z) > m or z.dtype != torch.float32))
        or (ep in (1, 3) and (b.shape != (528,) or b.dtype != torch.float32))
        or any(not t.is_contiguous() or t.device != x.device for t in (x, hi, lo, b, z, scales))
    ):
        raise ValueError("Invalid packed AlphaNet projection")
    if ep in (3, 4):
        out = x.new_empty((m, 2 * n), dtype=torch.float16)
    else:
        out = x.new_empty((m, n), dtype=torch.float32)
    if not m:
        return out
    bm, bn = (128, 64) if ep == 3 or ep == 4 and bwd == 128 else (64, 128)
    if n != 528:
        kind = 0
    wide = m * max(k * 2, n * 2) >= 2**31
    calls = triton.cdiv(m, bm)
    args = (x, hi, lo, b, z, out, scales, m, len(z) if ep == 5 else 0, k, n, ep)
    groups = n // bn - int(kind == 2)
    _launch73[(calls * groups,)](*args, bm, bn, wide, kind, num_warps=4, num_stages=3)
    if kind == 2:
        _launch73[(calls,)](*args, bm, bn, wide, 3, num_warps=4, num_stages=3)
    elif n == 528 and kind == 0:
        _launch73[(triton.cdiv(m, 64),)](*args, 64, 16, wide, 4, num_warps=2, num_stages=3)
    return out
