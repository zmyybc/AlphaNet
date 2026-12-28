"""Optional FP32 AlphaNet joint VJP with channel strips and a zero-vector path.

Pass (seg, front_variant_or_None, variant, initial_zero_vector) as the
last argument of Transpose18.apply. Only set initial_zero_vector for the
known zero state of the first message layer. A detached vector alone does
not imply that it is zero. Forward and saved tensors are identical to V13.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.gate_cache import decode60
from alphanet.infer._accelerated.joint_transpose import FrontTranspose, Transpose
from alphanet.infer._accelerated.projection_gemm import _scale
from alphanet.infer._accelerated.projection_tiles import transpose
from alphanet.infer._accelerated.vjp_storage import load51

# (channels per strip, warps per edge). Each program owns one complete edge.
# Smaller strips keep the 8+3 partial sums local until the final reduction.
_VARIANTS = ((64, 1), (128, 1), (256, 2), (256, 1))


@triton.jit
def _split78(out, off, v, scale, ok):
    x = v * scale
    a = x.to(tl.float16)
    b = (x - a.to(tl.float32)).to(tl.float16)
    tl.store(out + off, a, ok)
    tl.store(out + off + 528, b, ok)


@triton.jit
def _transpose18(
    X,
    V,
    R,
    D,
    U,
    I,
    J,
    W,
    B,
    GE,
    GS,
    GV,
    Q,
    DX,
    DV,
    DR,
    DU,
    S3: tl.constexpr,
    SH: tl.constexpr,
    ZERO: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_V: tl.constexpr,
    WIDE: tl.constexpr,
    T: tl.constexpr,
    SCALE=None,
    LOW=None,
    BITS: tl.constexpr = 0,
    TABLE=None,
    BINS=None,
    P78=None,
):
    e = tl.program_id(0)
    i = tl.load(I + e)
    j = tl.load(J + e)
    if WIDE:
        e = e.to(tl.int64)
        i = i.to(tl.int64)
        j = j.to(tl.int64)
    else:
        i = i.to(tl.int32)
        j = j.to(tl.int32)
    u0 = tl.load(U + 3 * e)
    u1 = tl.load(U + 3 * e + 1)
    u2 = tl.load(U + 3 * e + 2)
    dr0 = tl.full((T,), 0.0, tl.float32)
    dr1 = tl.full((T,), 0.0, tl.float32)
    dr2 = tl.full((T,), 0.0, tl.float32)
    dr3 = tl.full((T,), 0.0, tl.float32)
    dr4 = tl.full((T,), 0.0, tl.float32)
    dr5 = tl.full((T,), 0.0, tl.float32)
    dr6 = tl.full((T,), 0.0, tl.float32)
    dr7 = tl.full((T,), 0.0, tl.float32)
    du0 = tl.full((T,), 0.0, tl.float32)
    du1 = tl.full((T,), 0.0, tl.float32)
    du2 = tl.full((T,), 0.0, tl.float32)
    if SCALE is not None:
        peak = tl.full((T,), 0.0, tl.float32)
    for base in range(0, 176, T):
        h = base + tl.arange(0, T)
        ok = h < 176
        src = j * 528 + h
        dst = i * 528 + h
        off = e * 528 + h

        # The same scaled upstream vector drives db, dU and optional dV.
        t0 = tl.load(GV + dst, ok, 0.0) * SH
        t1 = tl.load(GV + dst + 176, ok, 0.0) * SH
        t2 = tl.load(GV + dst + 352, ok, 0.0) * SH
        db = t0 * u0 + t1 * u1 + t2 * u2
        g = tl.load(GE + e * 176 + h, ok, 0.0) + tl.load(GS + i * 176 + h, ok, 0.0)
        x3 = tl.load(X + src + 352, ok, 0.0)
        g1 = g * tl.load(X + src, ok, 0.0) + tl.load(Q + off, ok, 0.0)
        g3 = db * x3 + tl.load(Q + off + 352, ok, 0.0)
        # Even at V=0 the diagonal phase depends on the second gate. Keep
        # both its projection and radial VJPs, dropping only the vector term.
        g2 = tl.load(Q + off + 176, ok, 0.0)
        if not ZERO:
            x2 = tl.load(X + src + 176, ok, 0.0)
            da = t0 * tl.load(V + src, ok, 0.0)
            da += t1 * tl.load(V + src + 176, ok, 0.0)
            da += t2 * tl.load(V + src + 352, ok, 0.0)
            g2 += (da * x2) * S3

        if BITS >= 16 and BITS <= 18:
            if T == 64:
                strip = base // 64
            else:
                # Tail lanes must never read the next edge's scale.
                strip = tl.minimum(h, 175) // 64
            p1 = decode60(D, LOW, TABLE, BINS, off, e, h, ok, strip, 0, BITS)
            p2 = decode60(D, LOW, TABLE, BINS, off + 176, e, h, ok, strip, 1, BITS)
            p3 = decode60(D, LOW, TABLE, BINS, off + 352, e, h, ok, strip, 2, BITS)
        else:
            p1 = load51(D, LOW, off, ok, BITS)
            p2 = load51(D, LOW, off + 176, ok, BITS)
            p3 = load51(D, LOW, off + 352, ok, BITS)
        dg1 = g1 * p1
        dg2 = g2 * p2
        dg3 = g3 * p3
        a1 = tl.full((T,), 0.0, tl.float32)
        a2 = tl.full((T,), 0.0, tl.float32)
        a3 = tl.full((T,), 0.0, tl.float32)
        for k in tl.static_range(8):
            r = tl.load(R + e * 8 + k)
            w1 = tl.load(W + k * 528 + h, ok, 0.0)
            w2 = tl.load(W + k * 528 + 176 + h, ok, 0.0)
            w3 = tl.load(W + k * 528 + 352 + h, ok, 0.0)
            a1 = tl.fma(r, w1, a1)
            a2 = tl.fma(r, w2, a2)
            a3 = tl.fma(r, w3, a3)
            part = dg1 * w1 + dg2 * w2 + dg3 * w3
            if k == 0:
                dr0 += part
            elif k == 1:
                dr1 += part
            elif k == 2:
                dr2 += part
            elif k == 3:
                dr3 += part
            elif k == 4:
                dr4 += part
            elif k == 5:
                dr5 += part
            elif k == 6:
                dr6 += part
            else:
                dr7 += part
        a1 += tl.load(B + h, ok, 0.0)
        a2 += tl.load(B + 176 + h, ok, 0.0)
        a3 += tl.load(B + 352 + h, ok, 0.0)

        # Q starts as gpre @ q and ends as dD. Strips are disjoint.
        if SCALE is not None:
            peak = tl.maximum(
                peak, tl.maximum(tl.abs(g1 * a1), tl.maximum(tl.abs(g2 * a2), tl.abs(g3 * a3)))
            )
        if P78 is not None:
            # One CTA has read all of this row of Q. Repurpose its
            # private bytes as two half planes after all reads finish.
            tl.static_assert(T == 256)
            gain = _scale(tl.max(peak, 0))
            tl.debug_barrier()
            start = e * 1056 + h
            _split78(P78, start, g1 * a1, gain, ok)
            _split78(P78, start + 176, g2 * a2, gain, ok)
            _split78(P78, start + 352, g3 * a3, gain, ok)
        else:
            tl.store(Q + off, g1 * a1, ok)
            tl.store(Q + off + 176, g2 * a2, ok)
            tl.store(Q + off + 352, g3 * a3, ok)
        b3 = p3 * a3
        if NEED_X:
            tl.atomic_add(DX + src, g * (p1 * a1), ok, sem="relaxed")
            tl.atomic_add(DX + src + 352, db * b3, ok, sem="relaxed")
        if not ZERO:
            b2 = p2 * a2
            if NEED_X:
                tl.atomic_add(DX + src + 176, (da * b2) * S3, ok, sem="relaxed")
            if NEED_V:
                av = (x2 * b2) * S3
                tl.atomic_add(DV + src, t0 * av, ok, sem="relaxed")
                tl.atomic_add(DV + src + 176, t1 * av, ok, sem="relaxed")
                tl.atomic_add(DV + src + 352, t2 * av, ok, sem="relaxed")
        bv = x3 * b3
        du0 += t0 * bv
        du1 += t1 * bv
        du2 += t2 * bv

    if SCALE is not None:
        # All invalid lanes have zero input. No separate read of the
        # 528-wide adjoint is required by the first projection VJP.
        tl.store(SCALE + e, _scale(tl.max(peak, 0)))
    # In the one-warp configurations all eleven reductions are warp-local.
    tl.store(DR + 8 * e, tl.sum(dr0, 0))
    tl.store(DR + 8 * e + 1, tl.sum(dr1, 0))
    tl.store(DR + 8 * e + 2, tl.sum(dr2, 0))
    tl.store(DR + 8 * e + 3, tl.sum(dr3, 0))
    tl.store(DR + 8 * e + 4, tl.sum(dr4, 0))
    tl.store(DR + 8 * e + 5, tl.sum(dr5, 0))
    tl.store(DR + 8 * e + 6, tl.sum(dr6, 0))
    tl.store(DR + 8 * e + 7, tl.sum(dr7, 0))
    tl.store(DU + 3 * e, tl.sum(du0, 0))
    tl.store(DU + 3 * e + 1, tl.sum(du1, 0))
    tl.store(DU + 3 * e + 2, tl.sum(du2, 0))


class Transpose18(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v, r, d, u, i, j, mask, w, b, q, bq, setting):
        seg, front, variant, initial_zero = setting[:4]
        ctx.cache50 = setting[4] if len(setting) > 4 else None
        if v.size(2) != 176 or variant not in range(len(_VARIANTS)) or mask is not None:
            raise ValueError("Transpose18 requires hard-cutoff AlphaNet, H=176 and variant 0..3")
        ctx.config18 = _VARIANTS[variant]
        ctx.initial_zero18 = bool(initial_zero)
        if front is not None:
            return FrontTranspose.forward(ctx, x, v, r, d, u, i, j, mask, w, b, q, bq, front)
        return Transpose.forward(ctx, x, v, r, d, u, i, j, mask, w, b, q, bq, seg)

    @staticmethod
    @once_differentiable
    def backward(ctx, ge, gs, gv, gpre):
        x, v, r, d, u, i, j, _, w, b, q, *extra = ctx.saved_tensors
        low = extra[0] if extra else None
        if len(extra) == 3:
            low, table, bins = extra
            bits = ctx.bits60
            if bits not in (16, 17, 18):
                raise ValueError("Unexpected gate cache")
        else:
            table = bins = None
            bits = 0 if low is None else (24 if low.size(1) == 528 else 20)
        need_x, need_v = ctx.needs_input_grad[:2]
        zero = ctx.initial_zero18 and not need_v
        dx = torch.zeros_like(x) if need_x else None
        dv = torch.zeros_like(v) if need_v else None
        dr, du = torch.empty_like(r), torch.empty_like(u)
        dd = transpose(gpre.contiguous(), q)
        if len(d):
            t, warps = ctx.config18
            scales = dd.new_empty(len(d)) if ctx.cache50 is not None else None
            wide = max(len(d), len(x)) * 528 >= 2**31
            _transpose18[(len(d),)](
                x,
                v,
                r,
                d,
                u,
                i,
                j,
                w,
                b,
                ge.contiguous(),
                gs.contiguous(),
                gv.contiguous(),
                dd,
                dx if need_x else x,
                dv if need_v else v,
                dr,
                du,
                1.0 / math.sqrt(3.0),
                1.0 / math.sqrt(176.0),
                zero,
                need_x,
                need_v,
                wide,
                t,
                scales,
                low,
                bits,
                table,
                bins,
                num_warps=warps,
                num_stages=1,
            )
            if ctx.cache50 is not None:
                ctx.cache50.append((dd, dd._version, scales))
        return dx, dv, dr, dd, du, None, None, None, None, None, None, None, None
