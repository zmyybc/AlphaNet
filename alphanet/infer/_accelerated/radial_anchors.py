"""Experimental AlphaNet forward with radial anchors and rounded increments.

For the first matrix, center the 352 angular inputs at the isotropic
zero-vector value for the nearest radius. Keep the original three products
for the 32 radial inputs. For the second, subtract the corresponding SiLU
value and add back its exact (FP32 rounded) projection. All constants come
from this frozen model. No training, extrapolation or cross-frame state.

H uses high*high for the increment, W keeps the input correction, A keeps
the weight correction, F keeps both. The VJP always retains three products.
The derivative follows the original smooth arithmetic at the computed
preactivation. Forward rounding is not differentiated. The rounded modes
are for measured error studies on mild perturbations only.
"""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from alphanet.infer._accelerated.projection_gemm import _scale

CODES = {"H": 0, "W": 1, "A": 2, "F": 3}


@torch.no_grad()
def tables(first, second, x0):
    wa, ba = first
    wb, bb = second
    z = F.linear(x0, wa, ba)
    h = F.silu(z)
    y = F.linear(h, wb, bb)
    ctr = torch.stack((ba, wa[:, :352].sum(1)))
    return tuple(t.float().contiguous() for t in (ctr, h, y))


@torch.no_grad()
def install(model, code):
    code, sep, suffix = code.partition("-")
    if sep and suffix not in ("3", "23", "123", "0123"):
        raise ValueError("Apply centered products only to a trailing group of layers")
    start = int(suffix[0]) if suffix else 0
    if (
        not model.a.is_cuda
        or model.a.dtype != torch.float32
        or model.training
        or len(code) != 2
        or any(k not in CODES for k in code)
    ):
        raise ValueError("Expected frozen CUDA FP32 AlphaNet and two characters from HWAF")
    t = model._radial_table
    r = torch.arange(len(t), device=t.device, dtype=torch.double) / model._grid_density
    local = model.lin
    bias = local[0].bias.detach().double()
    c = F.linear(F.silu(bias), local[2].weight.double(), local[2].bias.double())
    angular = ((0.5 + 0.5 * torch.cos(r * math.pi / 5.0)) * c / math.sqrt(176.0)).float().contiguous()
    x0 = torch.cat((angular.double()[:, None].expand(-1, 352), t[:, 0, 184:216].double()), 1)
    a, b = map(CODES.get, code)
    model._center66 = (a, angular)
    model._center66_start = start
    for k, layer in enumerate(model.message_layers):
        if k < start:
            continue
        p = layer.dir_proj
        first = (p._packed_input.double(), p[0].bias.double())
        second = (p[2].weight.double(), p[2].bias.double())
        p._center66 = (a, b, angular, *tables(first, second, x0))


@triton.jit(do_not_specialize=["M"])
def _prepare(X, S, A, Grid, C, M, WIDE: tl.constexpr, KEEP: tl.constexpr):
    m = tl.program_id(0)
    if WIDE:
        m = m.to(tl.int64)
    k = tl.arange(0, 512)
    idx = tl.load(Grid + m)
    c = tl.load(C + idx)
    x = tl.load(X + m * 384 + k, k < 384, 0.0)
    x = tl.where(k < 352, x - c, x)
    scale = _scale(tl.max(tl.abs(x), 0))
    u = x * scale
    hi = u.to(tl.float16)
    lo = (u - hi.to(tl.float32)).to(tl.float16)
    tl.store(S + m, scale)
    if KEEP:
        tl.store(A + m * 768 + k, hi, k < 384)
        tl.store(A + m * 768 + 384 + k, lo, k < 384)
    else:
        tl.store(A + m * 416 + k, hi, k < 384)
        tl.store(A + m * 416 + 32 + k, lo, (k >= 352) & (k < 384))


@triton.jit
def _hidden(
    X,
    S,
    W,
    R,
    Grid,
    C,
    Mode,
    H0,
    Z,
    H,
    Scale,
    M,
    m,
    n,
    group,
    A: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    valid = m < M
    acc = tl.full((BM, BN), 0.0, tl.float32)
    stride: tl.constexpr = 768 if A == 1 or A == 3 else 416
    # Every full angular tile has width 32. The radial tile always
    # receives both correction terms irrespective of the selected mode.
    for it in range(0, 11):
        k = it * 32 + tl.arange(0, 32)
        off = m[:, None] * stride + k[None, :]
        q = n[None, :] * 384 + k[:, None]
        x = tl.load(X + off, valid[:, None], 0.0)
        w = tl.load(W + q)
        if A == 0:
            part = tl.dot(x, w)
        elif A == 1:
            part = tl.dot(tl.load(X + off + 384, valid[:, None], 0.0), w)
            part = tl.dot(x, w, part)
        elif A == 2:
            part = tl.dot(x, tl.load(R + q))
            part = tl.dot(x, w, part)
        else:
            part = tl.dot(tl.load(X + off + 384, valid[:, None], 0.0), w)
            part = tl.dot(x, tl.load(R + q), part)
            part = tl.dot(x, w, part)
        acc += part
    k = 352 + tl.arange(0, 32)
    q = n[None, :] * 384 + k[:, None]
    w = tl.load(W + q)
    x = tl.load(X + m[:, None] * stride + k[None, :], valid[:, None], 0.0)
    r = tl.load(X + m[:, None] * stride + stride - 32 + tl.arange(0, 32)[None, :], valid[:, None], 0.0)
    patch = tl.dot(r, w)
    patch = tl.dot(x, tl.load(R + q), patch)
    patch = tl.dot(x, w, patch)
    row = tl.load(Grid + m, valid, 0)
    factor = tl.load(C + row)
    offset = tl.load(Mode + n)[None, :] + factor[:, None] * tl.load(Mode + 528 + n)[None, :]
    scale = tl.load(S + m, valid, 1.0)
    z = (acc + patch) * ((1.0 / 1024.0) / scale[:, None]) + offset
    out = m[:, None] * 528 + n[None, :]
    sig = tl.sigmoid(z)
    if Z.dtype.element_ty == tl.int16:
        code = tl.floor((sig * (1.0 + z * (1.0 - sig)) - 0.5) * 54600.0 + 0.5)
        tl.store(Z + out, code.to(tl.int16), valid[:, None])
    else:
        tl.store(Z + out, z, valid[:, None])
    h = z * sig - tl.load(H0 + row[:, None] * 528 + n[None, :])
    largest = tl.max(tl.abs(h), axis=1)
    if B == 0 or B == 2:
        s = _scale(largest)
        tl.store(H + out, h * s[:, None], valid[:, None])
        tl.store(Scale + group * M + m, (1.0 / 1024.0) / s, valid)
    else:
        tl.store(H + out, h, valid[:, None])
        tl.store(Scale + group * M + m, largest, valid)


@triton.jit(do_not_specialize=["M"])
def _first(
    X,
    S,
    W,
    R,
    Grid,
    C,
    Mode,
    H0,
    Z,
    H,
    Scale,
    M,
    A: tl.constexpr,
    B: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // 9 * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    g = pid % 9
    if g == 8:
        _hidden(
            X, S, W, R, Grid, C, Mode, H0, Z, H, Scale, M, m, 512 + tl.arange(0, 16), g, A, B, BM, 16
        )
    else:
        _hidden(
            X, S, W, R, Grid, C, Mode, H0, Z, H, Scale, M, m, g * 64 + tl.arange(0, 64), g, A, B, BM, 64
        )


@triton.jit
def _out(H, S, W, R, Grid, Y0, Y, M, m, n, B: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    valid = m < M
    acc = tl.full((BM, BN), 0.0, tl.float32)
    if B == 1 or B == 3:
        peak = tl.full((BM,), 0.0, tl.float32)
        for j in tl.static_range(0, 9):
            peak = tl.maximum(peak, tl.load(S + j * M + m, valid, 0.0))
        scale = _scale(peak)
    # The 16-wide last group has its own scale and is never read
    # using the previous strip's exponent.
    for j in range(0, 17):
        k = j * 32 + tl.arange(0, 32)
        ok = k < 528
        off = m[:, None] * 528 + k[None, :]
        q = n[None, :] * 528 + k[:, None]
        h = tl.load(H + off, valid[:, None] & ok[None, :], 0.0)
        w = tl.load(W + q, ok[:, None], 0.0)
        if B == 0 or B == 2:
            if B == 0:
                part = tl.dot(h, w)
            else:
                part = tl.dot(h, tl.load(R + q, ok[:, None], 0.0))
                part = tl.dot(h, w, part)
            inv = tl.load(S + (j // 2) * M + m, valid, 0.0)
            acc += part * inv[:, None]
        else:
            v = h * scale[:, None]
            hi = v.to(tl.float16)
            lo = (v - hi.to(tl.float32)).to(tl.float16)
            part = tl.dot(lo, w)
            if B == 3:
                part = tl.dot(hi, tl.load(R + q, ok[:, None], 0.0), part)
            part = tl.dot(hi, w, part)
            acc += part
    if B == 1 or B == 3:
        acc *= (1.0 / 1024.0) / scale[:, None]
    row = tl.load(Grid + m, valid, 0)
    acc += tl.load(Y0 + row[:, None] * 528 + n[None, :])
    tl.store(Y + m[:, None] * 528 + n[None, :], acc, valid[:, None])


@triton.jit(do_not_specialize=["M"])
def _second(H, S, W, R, Grid, Y0, Y, M, B: tl.constexpr, WIDE: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // 5 * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    g = pid % 5
    if g == 4:
        _out(H, S, W, R, Grid, Y0, Y, M, m, 512 + tl.arange(0, 16), B, BM, 16)
    else:
        _out(H, S, W, R, Grid, Y0, Y, M, m, g * 128 + tl.arange(0, 128), B, BM, 128)


@torch.no_grad()
def prepare(x, bins, settings):
    kind, anchor = settings
    m = len(x)
    keep = kind in (1, 3)
    pitch = 768 if keep else 416
    if (
        x.ndim != 2
        or x.size(1) != 384
        or not x.is_contiguous()
        or x.dtype != torch.float32
        or bins.shape != (m,)
        or bins.dtype != torch.int32
        or not bins.is_contiguous()
        or not x.device == bins.device == anchor.device
    ):
        raise ValueError("Expected dense 384-wide descriptors and matching int32 indices")
    packed = x.new_empty((m, pitch), dtype=torch.float16)
    scale = x.new_empty(m)
    if m:
        _prepare[(m,)](x, scale, packed, bins, anchor, m, m * pitch >= 2**31, keep, num_warps=4)
    return scale, packed


@torch.no_grad()
def evaluate(proj, shared, grid, weights, z, audit=False):
    a, b, anchor, bias, h0, y0 = proj._center66
    scale, x = shared
    m = len(z)
    pitch = 768 if a in (1, 3) else 416
    if (
        z.shape != (m, 528)
        or z.dtype not in (torch.float32, torch.int16)
        or x.size(1) != pitch
        or len(x) < m
        or grid.shape != (m,)
        or grid.dtype != torch.int32
    ):
        raise ValueError("Inconsistent projection prefix")
    y = z.new_empty((m, 528), dtype=torch.float32)
    if not m:
        if audit:
            raise ValueError("Audit needs at least one row")
        return y
    (w, r), (v, q) = weights
    h = z.new_empty((m, 528), dtype=torch.float16 if b in (0, 2) else torch.float32)
    peaks = scale.new_empty(9, m)
    wide = m * max(pitch, 528) >= 2**31
    _first[(triton.cdiv(m, 128) * 9,)](
        x,
        scale,
        w,
        r,
        grid,
        anchor,
        bias,
        h0,
        z,
        h,
        peaks,
        m,
        a,
        b,
        wide,
        128,
        num_warps=4,
        num_stages=3,
    )
    _second[(triton.cdiv(m, 64) * 5,)](
        h, peaks, v, q, grid, y0, y, m, b, wide, 64, num_warps=4, num_stages=3
    )
    return (y, h, peaks) if audit else y
